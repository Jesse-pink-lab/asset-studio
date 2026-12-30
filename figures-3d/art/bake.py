"""Turns a dressed villager and their photographs into game files.

usage: python art/bake.py NAME [NAME ...]
Writes assets/models/folk/NAME.glb, with the pictures from art/tex/NAME_{skin,wear}{,_n,_r}.jpg inside it.
"""
import sys, time
import numpy as np, cv2, trimesh, xatlas, fast_simplification
from PIL import Image
from scipy.spatial import cKDTree
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent / "motion"))
import raster, views, hands, faces
from body import GB, GH, H as HM, B as BM, root, resting
from cast import CAST, face_of
from glb import Glb, embed
out_m, out_t = root.parent / "assets/models/folk", root / "tex"; out_m.mkdir(parents=True, exist_ok=True); out_t.mkdir(parents=True, exist_ok=True)
BUDGET = dict(main=11000, veil=4400, cowl=6500, wimple=2800, coif=2000, ties=400, apron=3200, belt=1000, tie=700, buckle=600, purse=1300, hose=2800, shoeL=1500, shoeR=1500, collar=1400, hat=4200, rollL=1100, rollR=1100, hair=3800, handL=3600, handR=3600, bun=1600)
SW, SH, WS = 2048, 1024, 2048
sm = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))
def vnorm(V, F):
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); N = np.zeros_like(V)
    for k in range(3): np.add.at(N, F[:, k], fn)
    return N / (np.linalg.norm(N, axis=1, keepdims=True) + 1e-12)
def slim(V, F, n):
    if n is None or len(F) <= n: return V, F
    v, f = fast_simplification.simplify(V.astype(np.float32), F.astype(np.int32), target_count=n, agg=4); return v.astype(np.float64), f.astype(np.int64)
def dilate(img, known, n=10):
    """Spreads colour past the edges of the charts so filtering never picks up the background."""
    img = img.copy(); k = known.astype(np.float32); acc = img * k[..., None]
    for _ in range(n):
        a, b = cv2.blur(acc, (3, 3)), cv2.blur(k, (3, 3)); new = (k == 0) & (b > 0); acc[new] = a[new] / b[new][:, None]; k[new] = 1
    lv = [(acc, k)]
    while min(lv[-1][0].shape[:2]) > 4: a, b = lv[-1]; lv.append((cv2.resize(a, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA), cv2.resize(b, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)))
    cur = lv[-1][0] / np.maximum(lv[-1][1], 1e-6)[..., None]
    for a, b in reversed(lv[:-1]): cur = np.where(b[..., None] > 0.999, a, cv2.resize(cur, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_LINEAR))
    return cur
def blur_in(x, k, s): return cv2.GaussianBlur(x * k, (0, 0), s) / np.maximum(cv2.GaussianBlur(k, (0, 0), s), 1e-3)
def lab(x): return cv2.cvtColor(np.clip(x, 0, 1).astype(np.float32).reshape(-1, 1, 3), cv2.COLOR_RGB2LAB).reshape(-1, 3)
def rgb(x): return cv2.cvtColor(x.astype(np.float32).reshape(-1, 1, 3), cv2.COLOR_LAB2RGB).reshape(-1, 3)
def bump(lum, known, fine, broad):
    """Tangent-space slopes from the photograph's own light and dark."""
    k = known.astype(np.float32); l = lum.astype(np.float32); a = blur_in(l, k, 0.8); h = (a - blur_in(l, k, 3.5)) * fine + (blur_in(l, k, 2.5) - blur_in(l, k, 14)) * broad; h = h * k; gx, gy = cv2.Sobel(h, cv2.CV_32F, 1, 0, scale=0.125), cv2.Sobel(h, cv2.CV_32F, 0, 1, scale=0.125); e = cv2.erode(known.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0; return np.where(e, -gx, 0), np.where(e, gy, 0)

def pictures(name, path=None, wear=None):
    t = lambda k: str(out_t / f"{name}_{k}.jpg"); embed(path or out_m / f"{name}.glb", {0: dict(base=t("skin"), normal=t("skin_n"), rough=t("skin_r"), strength=0.7), 1: dict(base=wear or t("wear"), normal=t("wear_n"), rough=t("wear_r"), strength=0.45)})
class Baker:
    def __init__(self, name):
        self.name = name; self.d, self.keys, self.V, self.F, self.part = views.load(name); self.b = np.load(root / "build" / f"{name}_body.npz"); self.views = []
        for v in views.VIEWS: w = views.View(name, v, self.V, self.F, self.part, [i for i, k in enumerate(self.keys) if k.startswith("hand")]); w.stat = w.register(); w.lum = w.warped.astype(np.float32) / 255; self.views.append(w)
        self.hiN = vnorm(self.V, self.F); self.off = {}; n = 0
        for i, k in enumerate(self.keys): m = len(self.d[f"{k}/V"]); self.off[k] = (n, n + m, i); n += m
    def get(self, k, a): return self.d[f"{k}/{a}"]
    def sample(self, P, N, pid, sharp=3.0):
        """Colour of surface points from the photographs: per view colour and trust."""
        C, W = [], []
        for w in self.views:
            xy = w.project(P); x, y = xy[:, 0].astype(np.float32), xy[:, 1].astype(np.float32); inside = (x > 2) & (y > 2) & (x < w.W - 3) & (y < w.H - 3); xi, yi = np.clip(x.astype(int), 0, w.W - 1), np.clip(y.astype(int), 0, w.H - 1); near = P @ w.dir > w.z[yi, xi] - 0.011
            face = np.clip(N @ w.dir, 0, 1); same = getattr(w, "_same", None)
            if same is None: p = w.part; e = np.zeros(p.shape, np.uint8); e[1:] |= p[1:] != p[:-1]; e[:-1] |= p[1:] != p[:-1]; e[:, 1:] |= p[:, 1:] != p[:, :-1]; e[:, :-1] |= p[:, 1:] != p[:, :-1]; w.agree = self.agree(w); w._same = same = np.minimum(cv2.distanceTransform(1 - e, cv2.DIST_L2, 5), cv2.distanceTransform(w.good.astype(np.uint8), cv2.DIST_L2, 5)).astype(np.float32)
            n = len(x); pad = -n % 4096; gx, gy = np.pad(x - 0.5, (0, pad)).reshape(-1, 4096), np.pad(y - 0.5, (0, pad)).reshape(-1, 4096); rm = lambda im, q=cv2.INTER_LINEAR: np.concatenate([cv2.remap(im, a, b, q, borderMode=cv2.BORDER_REPLICATE) for a, b in zip(np.array_split(gx, max(1, len(gx) // 8000 + 1)), np.array_split(gy, max(1, len(gy) // 8000 + 1)))]).reshape((-1,) + im.shape[2:])[:n]
            C.append(rm(w.lum, cv2.INTER_CUBIC)); W.append(inside * near * sm(0.10, 0.45, face) * face ** sharp * (0.004 + 0.996 * sm(2.2, 6.5, rm(same))) * np.clip(rm(w.agree), 0.0, 1))
        return np.stack(C), np.stack(W)
    def agree(self, w):
        L = cv2.cvtColor(w.lum.clip(0, 1), cv2.COLOR_RGB2LAB); L = cv2.GaussianBlur(L, (0, 0), 1.2); p = w.part; ids = [i for i in np.unique(p[p >= 0])]; med = {}; ker = np.ones((9, 9), np.uint8)
        for i in ids: m = p == i; c = cv2.erode(m.astype(np.uint8), ker) > 0; c = c if c.sum() > 80 else m; med[i] = np.median(L[c], 0)
        out = np.ones(p.shape, np.float32); W = np.array([0.6, 1.4, 1.4]); own = np.full(p.shape, 99.0, np.float32)
        for i in ids: m = p == i; own[m] = np.linalg.norm((L[m] - med[i]) * W, axis=1)
        for i in ids:
            near = (cv2.dilate((p == i).astype(np.uint8), np.ones((31, 31), np.uint8)) > 0) & (p != i) & (p >= 0); far = np.zeros(p.shape, bool)
            for j in ids:
                if j != i and np.linalg.norm((med[i] - med[j]) * W) > 13: far |= p == j
            near &= far; o = np.linalg.norm((L[near] - med[i]) * W, axis=1); out[near] = np.minimum(out[near], sm(1.5, -4.0, own[near] - o))
        return cv2.erode(out, np.ones((3, 3), np.uint8))
    def ao(self, P, N, rays=56, reach=0.22):
        t = trimesh.Trimesh(self.V, self.F, process=False); r = trimesh.ray.ray_pyembree.RayMeshIntersector(t); g = np.random.default_rng(1); out = np.zeros(len(P)); a = np.where(np.abs(N[:, :1]) > 0.9, [[0, 1.0, 0]], [[1.0, 0, 0]]); T = np.cross(N, a); T /= np.linalg.norm(T, axis=1, keepdims=True); Bt = np.cross(N, T)
        for k in range(rays): u, p = (k + 0.5) / rays, 2.399963 * k + g.uniform(0, 6.28, len(P)); s = np.sqrt(u); D = T * (np.cos(p) * s)[:, None] + Bt * (np.sin(p) * s)[:, None] + N * np.sqrt(1 - u); hit = r.intersects_first(P + N * 0.004 + D * 0.002, D); h = hit >= 0; c = self.V[self.F[hit]].mean(1); out += h * (np.linalg.norm(c - P, axis=1) < reach)
        return 1 - out / rays

    # ---- Clothes --------------------------------------------------------------------------------------------------
    def wear(self):
        ks = [k for k in self.keys if str(self.get(k, "kind")) in ("photo", "straw")]; at = xatlas.Atlas(); lo = {}
        for k in ks: V, F = slim(self.get(k, "V").astype(np.float64), self.get(k, "F"), BUDGET.get(k)); lo[k] = (V, F); at.add_mesh(V.astype(np.float32), F.astype(np.uint32), vnorm(V, F).astype(np.float32))
        co, po = xatlas.ChartOptions(), xatlas.PackOptions(); co.max_iterations = 2; co.normal_deviation_weight = 1.2; co.max_cost = 3.0; po.resolution = WS; po.padding = 5; po.bilinear = True; at.generate(co, po); mesh, n = dict(V=[], N=[], uv=[], F=[], pid=[], W=[], hi=[]), 0
        for q, k in enumerate(ks):
            m, f, uv = at[q]; V, F = lo[k]; a, b, i = self.off[k]; H = self.V[a:b]; _, j = cKDTree(H).query(V, k=3); hn = self.hiN[a:b][j[:, 0]]; mesh["V"].append(V[m]); mesh["N"].append(vnorm(V, F)[m]); mesh["hi"].append(j[m, 0] + a); mesh["uv"].append(uv); mesh["F"].append(f.astype(np.int64) + n); mesh["pid"].append(np.full(len(m), i)); mesh["W"].append(self.get(k, "w")[j[m, 0]]); n += len(m)
        m = {k: np.concatenate(v) for k, v in mesh.items()}; F, uv = m["F"], m["uv"]; self.w_mesh = m; px = np.stack([uv[:, 0] * WS, uv[:, 1] * WS], 1); tid, bar = raster.fill(px[F].astype(np.float64), WS, WS); ys, xs = np.nonzero(tid >= 0); t, b = tid[ys, xs], bar[ys, xs].astype(np.float64); P = np.einsum("nk,nkc->nc", b, m["V"][F[t]]); Nl = np.einsum("nk,nkc->nc", b, m["N"][F[t]]); Nl /= np.linalg.norm(Nl, axis=1, keepdims=True) + 1e-9; pid = m["pid"][F[t, 0]]
        # Fine normals from the full mesh.
        Nh = np.zeros_like(P); Ps = np.zeros_like(P)
        for k in ks: a, b2, i = self.off[k]; q = pid == i; d, j = cKDTree(self.V[a:b2]).query(P[q], k=4, workers=-1); w = 1 / (d + 5e-4) ** 2; w *= np.einsum("nkc,nc->nk", self.hiN[a:b2][j], Nl[q]) > 0.1; w += 1e-9; w /= w.sum(1, keepdims=True); Nh[q] = np.einsum("nk,nkc->nc", w, self.hiN[a:b2][j])
        Nh /= np.linalg.norm(Nh, axis=1, keepdims=True) + 1e-9; C, W = self.sample(P, Nh, pid)
        # The front photograph sets the colour of each piece; the others are shifted to agree where they overlap.
        for i in np.unique(pid):
            q = pid == i
            for v in (1, 2, 3):
                refs = [r for r in (0, 1) if r != v and r < v]
                for r in refs:
                    o = q & (W[r] > 0.03) & (W[v] > 0.03)
                    if o.sum() > 400: C[v][q] += np.clip(np.median(C[r][o] - C[v][o], 0), -0.10, 0.10) * 0.9; break
        k = W ** 2; tot = k.sum(0); col = np.einsum("vn,vnc->nc", k, C) / np.maximum(tot, 1e-9)[:, None]; seen = W.max(0) > 0.035; self.cover = seen.mean()
        # Colour that belongs to the garment next door (a hood's red on the tunic under it) is not believed; that place is filled from its own cloth.
        L_ = lab(col); kinds_ = [i for i in np.unique(pid) if ((pid == i) & seen).sum() > 400]; med = {i: np.median(L_[(pid == i) & seen], 0) for i in kinds_}; w3 = np.array([0.6, 1.4, 1.4])
        for i in kinds_:
            q = np.nonzero((pid == i) & seen)[0]; own = np.linalg.norm((L_[q] - med[i]) * w3, axis=1); bad = np.zeros(len(q), bool)
            for j in kinds_:
                if j != i and np.linalg.norm((med[i] - med[j]) * w3) > 16: bad |= (np.linalg.norm((L_[q] - med[j]) * w3, axis=1) < own - 3) & (own > 12)
            if bad.mean() < 0.6: seen[q[bad]] = False
        for i in np.unique(pid):
            q = pid == i; s, u = np.nonzero(q & seen)[0], np.nonzero(q & ~seen)[0]; key = self.keys[i]
            if str(self.get(key, "kind")) == "straw": u = np.nonzero(q)[0]; col[u] = self.straw(key, P[u], i); continue
            if len(u) == 0: continue
            if len(s) < 50: col[u] = np.clip(self.get(key, "c"), 0, 1) ** (1 / 2.2); continue
            g = np.random.default_rng(i); s = g.choice(s, min(len(s), 160000), replace=False); tr = cKDTree(P[s]); jit = g.normal(0, 0.010, (len(u), 3)); d, j = tr.query(P[u] + jit, k=1, workers=-1); d2, j2 = tr.query(P[u], k=24, workers=-1); broad = col[s][j2].mean(1); fine = col[s][j]; col[u] = np.clip(broad + (fine - broad) * 0.75, 0, 1)
        for key, goal in CAST[self.name].get("dye", {}).items():
            q = pid == self.off[key][2]; L = lab(col[q]); m0 = np.median(L, 0); col[q] = rgb(np.array(goal, float) + (L - m0) * [1.0, 0.8, 0.8])
        img = np.zeros((WS, WS, 3), np.float32); img[ys, xs] = np.clip(col, 0, 1); known = tid >= 0; self.w_known = known; full = dilate(img, known); lum = full @ np.array([0.3, 0.59, 0.11], np.float32); gx, gy = bump(lum, known, 9.0, 5.0)
        # Tangent frames of the light mesh, to carry over folds that the lighter mesh lost.
        e1, e2 = m["V"][F[:, 1]] - m["V"][F[:, 0]], m["V"][F[:, 2]] - m["V"][F[:, 0]]; u1, u2 = uv[F[:, 1]] - uv[F[:, 0]], uv[F[:, 2]] - uv[F[:, 0]]; det = u1[:, 0] * u2[:, 1] - u2[:, 0] * u1[:, 1]; det = np.where(np.abs(det) < 1e-12, 1e-12, det); T = (e1 * u2[:, 1:] - e2 * u1[:, 1:]) / det[:, None]; T = T[t]; T -= Nl * np.einsum("nc,nc->n", T, Nl)[:, None]; T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-9; Bt = np.cross(Nl, T) * np.sign(-det[t])[:, None]
        nx, ny = np.einsum("nc,nc->n", Nh, T), np.einsum("nc,nc->n", Nh, Bt); nz = np.maximum(np.einsum("nc,nc->n", Nh, Nl), 0.25); lim = 0.8; ox, oy = np.clip(nx / nz, -lim, lim), np.clip(ny / nz, -lim, lim); sl = np.zeros((WS, WS, 3), np.float32); sl[ys, xs, 0] = ox; sl[ys, xs, 1] = oy; sl[..., 0] += gx; sl[..., 1] += gy; sl[..., 2] = 1; sl = np.where(known[..., None], sl, [0, 0, 1]).astype(np.float32); sl /= np.linalg.norm(sl, axis=2, keepdims=True); self.wear_n = dilate(sl * 0.5 + 0.5, known, 6); self.wear_c = full
        r = np.zeros((WS, WS), np.float32); r[ys, xs] = np.array([float(self.get(k, "rough")) for k in self.keys])[pid]; r += (0.5 - lum) * 0.10 * (r < 0.8); self.wear_r = dilate(np.repeat(np.clip(r, 0.2, 1)[..., None], 3, 2), known, 6)
    def straw(self, key, P, i):
        """Plaited straw laid in rings, one braid of the tile per ring."""
        im = np.asarray(Image.open(root / "refs/cloth_straw.png").convert("RGB").resize((270, 270), Image.LANCZOS)).astype(np.float32) / 255; size, row = im.shape[0], im.shape[0] / 15.0; a, b, _ = self.off[key]; V = self.V[a:b]; d, q = cKDTree(V).query(P, k=4, workers=-1); k = 1 / (d + 1e-4); rl = (self.get(key, "polar")[q, 1] * k).sum(1) / k.sum(1); c = V.mean(0); H = P - [c[0], 0, c[2]]; th = np.arctan2(H[:, 0], H[:, 2]); rad = np.hypot(H[:, 0], H[:, 2]); wide = 0.0165; ring = np.floor(rl / wide).astype(int); mean = np.bincount(ring, rad) / np.maximum(np.bincount(ring), 1); n = np.maximum(np.round(2 * np.pi * mean * (row / wide) / size), 1)[ring]; u = ((th / (2 * np.pi) + ring * 0.37) * n * size) % size; v = (ring % 15) * row + (rl / wide - ring) * (row - 1) + 0.5
        return np.concatenate([cv2.remap(im, x.astype(np.float32).reshape(-1, 1), y.astype(np.float32).reshape(-1, 1), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP).reshape(-1, 3) for x, y in zip(np.array_split(u, len(P) // 30000 + 1), np.array_split(v, len(P) // 30000 + 1))]) * np.array([0.92, 0.92, 0.95])

    # ---- Head, hands, eyes and hair -------------------------------------------------------------------------------
    def skin(self):
        name, c = self.name, CAST[self.name]; b = self.b; S = np.zeros((SH, SW, 3), np.float32); rough = np.full((SH, SW), 0.55, np.float32); port = np.asarray(Image.open(root / "skin" / f"{face_of(name)}.png").convert("RGB")).astype(np.float32) / 255; seen = np.asarray(Image.open(root / "skin" / f"{face_of(name)}_seen.png")).astype(np.float32) / 255
        Hv = b["head"].astype(np.float64); HF, Huv = b["head_tri"], b["head_uv"]; sk = GH["skin"][HF].all(1); q = np.nonzero(sk)[0]; pu = Huv[q].astype(np.float64) * 1024; pu[..., 1] = 1024 - pu[..., 1]; tid, bar = raster.fill(pu, 1024, 1024); ys, xs = np.nonzero(tid >= 0); t, w = q[tid[ys, xs]], bar[ys, xs].astype(np.float64)
        shell = Hv.copy(); hk = self.get("hair", "src") if "hair" in self.keys else None
        if hk is not None: shell[hk] = self.get("hair", "V")
        P = np.einsum("nk,nkc->nc", w, shell[HF[t]]); N0 = vnorm(Hv, HF[sk]); N = np.einsum("nk,nkc->nc", w, N0[HF[t]]); N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-9; C, W = self.sample(P, N, None, 2.0); W[0] *= 0.25; k = W ** 2; tot = k.sum(0); alt = np.einsum("vn,vnc->nc", k, C) / np.maximum(tot, 1e-9)[:, None]; ok = W.max(0) > 0.03; base, known = port[ys, xs], seen[ys, xs]; hairy = np.zeros(len(P))
        if hk is not None: on = np.zeros(len(Hv)); on[hk] = 1; hairy = np.einsum("nk,nk->n", w, on[HF[t]])
        for z in (hairy > 0.5, hairy <= 0.5):
            o = z & ok & (known > 0.9)
            if o.sum() > 300: alt[z] = rgb(lab(alt[z]) + (lab(base[o]).mean(0) - lab(alt[o]).mean(0)) * [0.8, 0.9, 0.9])
        mix = np.where(ok, 1 - known, 0)[:, None]; col = base * (1 - mix) + alt * mix; lost = (~ok) & (known < 0.5); sure = np.ones(len(P), bool)
        if hk is not None and ((hairy > 0.8) & (known > 0.9)).sum() > 300:      # a hat seen where hair should be, or anything else that is not of this hair's colour
            u, v = lab(col), (hairy > 0.8) & (known > 0.9); mid = np.median(u[v], 0); off = np.abs(u - mid) / np.maximum(np.percentile(np.abs(u[v] - mid), 70, 0) * 1.8, [16, 5, 7]); lost |= (hairy > 0.5) & (known < 0.9) & (off.max(1) > 1.0); sure = off.max(1) < 0.8
        if hk is not None and (lost & (hairy > 0.5)).any():      # crown seen by no camera: comb the nearest seen hair over it
            u = np.nonzero(lost & (hairy > 0.5))[0]; s = np.nonzero(~lost & (hairy > 0.8) & sure)[0]; g = np.random.default_rng(3); s = g.choice(s, min(len(s), 120000), replace=False); tr = cKDTree(P[s] * [1, 0.35, 0.35]); _, j = tr.query((P[u] + g.normal(0, 0.0012, (len(u), 3))) * [1, 0.35, 0.35], k=1, workers=-1); _, j2 = tr.query(P[u] * [1, 0.35, 0.35], k=30, workers=-1); col[u] = np.clip(col[s][j2].mean(1) * 0.35 + col[s][j] * 0.65, 0, 1)
        if c.get("hair") is not None:      # dyes what looks like hair, not the forehead under its edge
            u = lab(col); fc = np.zeros(len(Hv)); fc[GH["left_cheek_region"] | GH["right_cheek_region"]] = 1; light = np.median(u[np.einsum("nk,nk->n", w, fc[HF[t]]) > 0.9, 0]); dark = np.median(u[(hairy > 0.9) & (known > 0.9), 0]) if ((hairy > 0.9) & (known > 0.9)).any() else light - 25
            like = np.zeros((1024, 1024), np.float32); like[ys, xs] = u[:, 0]; on_ = (tid >= 0).astype(np.float32); like = cv2.GaussianBlur(like, (0, 0), 5) / np.maximum(cv2.GaussianBlur(on_, (0, 0), 5), 1e-3); like = sm(0.25, 0.75, (light - like[ys, xs]) / max(light - dark, 6)); like = np.where(known < 0.5, 1, like); dye = np.zeros((1024, 1024), np.float32); dye[ys, xs] = np.clip(hairy, 0, 1) * like; dye = cv2.GaussianBlur(dye, (0, 0), 4); col = rgb(u + np.outer(dye[ys, xs], c["hair"]))
        sock = np.zeros(len(Hv)); sock[GH["mouth_sock"]] = 1; so = np.einsum("nk,nk->n", w, sock[HF[t]])[:, None]; col = col * (1 - so) + np.array([0.20, 0.085, 0.075]) * so
        face = np.zeros((1024, 1024, 3), np.float32); face[ys, xs] = col; S[:, :1024] = dilate(face, tid >= 0, 8); hm = np.zeros((1024, 1024), np.float32); hm[ys, xs] = hairy; hm = cv2.GaussianBlur(hm, (0, 0), 3); rough[:, :1024] = 0.50 + 0.10 * hm; lips = np.zeros(len(Hv)); lips[GH["upper_lip"] | GH["lower_lip"]] = 1; lm = np.zeros((1024, 1024), np.float32); lm[ys, xs] = np.einsum("nk,nk->n", w, lips[HF[t]]); rough[:, :1024] -= 0.10 * cv2.GaussianBlur(lm, (0, 0), 4); fore = GH["forehead_region"] | GH["nose_region"]; fm = np.zeros((1024, 1024), np.float32); fm[ys, xs] = np.einsum("nk,nk->n", w, fore.astype(float)[HF[t]]); rough[:, :1024] -= 0.06 * cv2.GaussianBlur(fm, (0, 0), 14)
        cheek = np.zeros(len(Hv)); cheek[GH["left_cheek_region"] | GH["right_cheek_region"]] = 1; ck = np.einsum("nk,nk->n", w, cheek[HF[t]]) > 0.9; tone = lab(col[ck]).mean(0)
        # Hands, from the four-sided hand photographs of the matching kind of hand.
        kind, model = c.get("hands", ("man", "farmer")); Q, _ = hands.flat(model); mir = BM["mirror_indices"]; sheet = np.asarray(Image.open(root / "refs" / f"hand_{kind}.png").convert("RGB")).astype(np.float32) / 255; at = xatlas.Atlas(); hs = {}
        for s in "LR":
            V, F = slim(self.get("hand" + s, "V").astype(np.float64), self.get("hand" + s, "F"), BUDGET["hand" + s]); _, j = cKDTree(self.get("hand" + s, "V")).query(V); hs[s] = (V, F, j); at.add_mesh(V.astype(np.float32), F.astype(np.uint32), vnorm(V, F).astype(np.float32))
        co, po = xatlas.ChartOptions(), xatlas.PackOptions(); co.max_iterations = 3; co.normal_deviation_weight = 0.6; co.max_cost = 6; po.resolution = 1024; po.padding = 5; at.generate(co, po); ah = max(at[0][2][:, 1].max(), at[1][2][:, 1].max()); aw = max(at[0][2][:, 0].max(), at[1][2][:, 0].max()); fit = min(1.0 / aw, 0.75 / ah); hand = {}
        for z, s in enumerate("LR"):
            m, f, uv = at[z]; V, F, j = hs[s]; src = self.get("hand" + s, "src")[j]; src = src if s == "L" else mir[src]; fp = Q[src]; fn = vnorm(fp[m], f.astype(np.int64)); fn = fn if s == "L" else -fn; ax = np.stack([uv[:, 0] * fit * 1024, uv[:, 1] * fit * 1024], 1); tid2, bar2 = raster.fill(ax[f.astype(np.int64)].astype(np.float64), 1024, 768); y2, x2 = np.nonzero(tid2 >= 0); tt, ww = f.astype(np.int64)[tid2[y2, x2]], bar2[y2, x2]; p = np.einsum("nk,nkc->nc", ww, fp[m][tt]); n = np.einsum("nk,nkc->nc", ww, fn[tt]); n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9; acc, sw = np.zeros((len(p), 3)), np.zeros(len(p)); full = np.concatenate([self.get("handL", "src")]); lf = self.get("handL", "F")
            for k2 in range(4):
                a2 = np.deg2rad(hands.VIEWS[k2][1]); vp, vh = hands.view(p, k2), hands.view(Q, k2); d = np.array([np.sin(a2), 0, np.cos(a2)]); ppm = 1536 / hands.SPAN[0]; xy = np.stack([768 + vp[:, 0] * ppm, 512 - vp[:, 1] * ppm], 1).astype(np.float32); hx = np.stack([768 + vh[:, 0] * ppm, 512 - vh[:, 1] * ppm], 1); key = f"_z{k2}"
                if not hasattr(self, key): hf = BM["triangles"]; mm = (GB["left_hand"] | GB["left_forearm"])[hf].any(1) | np.isin(hf, full).all(1); _, zb = raster.depth(hx[hf[mm]].astype(np.float64), vh[:, 2][hf[mm]].astype(np.float64), 1536, 1024); setattr(self, key, zb)
                zb = getattr(self, key); xi, yi = np.clip(xy[:, 0].astype(int), 0, 1535), np.clip(xy[:, 1].astype(int), 0, 1023); vis = vp[:, 2] > zb[yi, xi] - 0.004; ff = np.clip(n @ d, 0, 1); edge = cv2.erode((zb > -1e8).astype(np.uint8), np.ones((9, 9), np.uint8)); wt = (vis * sm(0.15, 0.6, ff) * ff ** 3 * (0.03 + 0.97 * edge[yi, xi]) * (xy[:, 1] < 1018)) ** 2; pad = -len(xy) % 1024; gg = np.pad(xy, ((0, pad), (0, 0)), mode="edge").reshape(-1, 1024, 2); cc = cv2.remap(sheet, gg[..., 0] - 0.5, gg[..., 1] - 0.5, cv2.INTER_CUBIC).reshape(-1, 3)[:len(xy)]; acc += cc * wt[:, None]; sw += wt
            good = sw > 1e-5; cl = np.zeros((len(p), 3)); cl[good] = acc[good] / sw[good, None]
            if (~good).any(): _, jj = cKDTree(p[good]).query(p[~good] + np.random.default_rng(4).normal(0, 0.003, (int((~good).sum()), 3))); cl[~good] = cl[good][jj]
            lb = lab(cl); mean = lb.mean(0); goal = 0.40 * mean + 0.60 * tone; goal[0] = 0.48 * mean[0] + 0.52 * tone[0]; cl = rgb(lb + (goal - mean)); soot = c.get("soot", 0)
            if soot: cl *= (1 - soot * (0.35 + 0.65 * sm(0.02, 0.16, p[:, 1])) * (0.7 + 0.3 * np.sin(p[:, 0] * 33 + 2 * np.sin(p[:, 1] * 17)) * np.sin(p[:, 1] * 23 + p[:, 2] * 31)))[:, None]
            blk = np.zeros((768, 1024, 3), np.float32); blk[y2, x2] = np.clip(cl, 0, 1); hand[s] = (blk, tid2 >= 0, V[m], vnorm(V, F)[m], f.astype(np.int64), np.stack([(1024 + ax[:, 0]) / SW, ax[:, 1] / SH], 1), j[m])
        both = hand["L"][0] * hand["L"][1][..., None] + hand["R"][0] * (hand["R"][1] & ~hand["L"][1])[..., None]; S[:768, 1024:] = dilate(both, hand["L"][1] | hand["R"][1], 8); rough[:768, 1024:] = 0.58
        # Hair strands and the eye.
        hc = np.clip(self.get("hair", "c"), 1e-4, 1) ** (1 / 2.2) if hk is not None else np.array([0.3, 0.22, 0.15]); g = np.random.default_rng(5); st = np.zeros((256, 512), np.float32)
        for scale, amp in ((1, 0.35), (2, 0.35), (5, 0.4), (14, 0.35)): r = g.normal(0, 1, (10, 512 // scale + 1)).astype(np.float32); r = cv2.resize(r, (512, 256), interpolation=cv2.INTER_CUBIC); st += r * amp
        top = lab(col[hairy > 0.9]).mean(0) if (hairy > 0.9).sum() > 100 else lab(hc[None])[0]; strands = rgb((top + np.stack([st.ravel() * 8.5, st.ravel() * 0.8, st.ravel() * 1.6], 1))).reshape(256, 512, 3); S[768:, 1024:1536] = np.clip(strands, 0, 1); rough[768:, 1024:1536] = 0.52
        from outfit import IRIS
        ir = np.asarray(Image.open(root / "refs/iris.png").convert("RGB")).astype(np.float32) / 255; qx, qy = IRIS[c["eyes"]]; hsz = ir.shape[0] // 2; e = cv2.resize(ir[qy * hsz:(qy + 1) * hsz, qx * hsz:(qx + 1) * hsz], (256, 256), interpolation=cv2.INTER_AREA); yy, xx = np.mgrid[0:256, 0:256] / 255.0 - 0.5; rr = np.hypot(xx, yy); e *= (1 - 0.42 * sm(0.02, -0.22, yy) - 0.30 * sm(0.24, 0.46, np.abs(xx)) - 0.10 * sm(0.10, 0.26, yy))[..., None]; e *= np.array([0.93, 0.90, 0.87]); e[..., :] += 0.55 * np.exp(-(((xx + 0.055) / 0.020) ** 2 + ((yy + 0.075) / 0.024) ** 2))[..., None]; S[768:, 1536:1792] = np.clip(e, 0, 1); rough[768:, 1536:1792] = 0.07; self.skin_c = S; self.skin_r = rough; lum = S @ np.array([0.3, 0.59, 0.11], np.float32); kn = np.ones((SH, SW), bool); gx, gy = bump(lum, kn, 5.0, 1.6); gx[768:, 1536:] = 0; gy[768:, 1536:] = 0; gx[:, :1024] *= 1; nn = np.stack([gx, gy, np.ones_like(gx)], -1); nn /= np.linalg.norm(nn, axis=2, keepdims=True); self.skin_n = nn * 0.5 + 0.5
        # Mesh: head, hair shell, locks, bun, eyes, hands.
        M = dict(V=[], N=[], uv=[], F=[], W=[], tint=[], mv={k: [] for k in ("blink", "smile", "talk", "brow")}); n = 0; R = b["R"]; neutral = resting(name); sh = {k: v @ R.T for k, v in faces.shapes(neutral).items() if k[0] != "_"}
        def corner(V, F, uv):
            """Splits vertices where the texture layout has a seam."""
            key = np.concatenate([F.reshape(-1, 1), np.round(uv.reshape(-1, 2) * 8192).astype(np.int64)], 1); u, ix, inv = np.unique(key, axis=0, return_index=True, return_inverse=True); return u[:, 0], inv.reshape(-1, 3), uv.reshape(-1, 2)[ix]
        def push(V, N, uv, F, W, tint=1.0, mv={}):
            nonlocal n
            M["V"].append(V); M["N"].append(N); M["uv"].append(uv); M["F"].append(F + n); M["W"].append(W); M["tint"].append(np.broadcast_to(np.asarray(tint, np.float64).reshape(-1, 1), (len(V), 3)))
            for k in M["mv"]: M["mv"][k].append(mv.get(k, np.zeros((len(V), 3))))
            n += len(V)
        hv, hf, src = self.get("head", "V").astype(np.float64), self.get("head", "F").astype(np.int64), self.get("head", "src"); hn = N0[src]; a = self.ao(hv, hn, 40, 0.10); cover = [k for k in ("coif", "veil", "hat", "wimple", "cowl", "hair", "main") if k in self.keys]; hid = a < 0.05; hid[GH["mouth_sock"][src] | GH["lower_lip"][src] | GH["upper_lip"][src]] = False; e2 = np.unique(np.sort(np.concatenate([hf[:, [0, 1]], hf[:, [1, 2]], hf[:, [2, 0]]]), 1), axis=0)
        for _ in range(4): open_ = np.zeros(len(hv), bool); open_[e2[:, 0]] |= ~hid[e2[:, 1]]; open_[e2[:, 1]] |= ~hid[e2[:, 0]]; hid &= ~open_
        keep = ~hid[hf].all(1); hf = hf[keep]; huv = self.get("head", "uv")[keep].astype(np.float64); huv = np.stack([huv[..., 0] * 0.5, 1 - huv[..., 1]], -1); u, f, uv = corner(hv, hf, huv); push(hv[u], hn[u], uv, f, self.get("head", "w")[u], 1, {k: v[src[u]] for k, v in sh.items()})
        if hk is not None:
            v, f0 = self.get("hair", "V").astype(np.float64), self.get("hair", "F").astype(np.int64); huv = self.get("hair", "uv").astype(np.float64); huv = np.stack([huv[..., 0] * 0.5, 1 - huv[..., 1]], -1); u, f, uv = corner(v, f0, huv); push(v[u], vnorm(v, f0)[u], uv, f, self.get("hair", "w")[u])
            for key in ("locks", "bun"):
                if key in self.keys:
                    v, f0 = self.get(key, "V").astype(np.float64), self.get(key, "F").astype(np.int64); al, ac = self.get(key, "along"), self.get(key, "across"); sd = np.repeat(np.random.default_rng(6).random(len(v) // 18 + 1), 18)[:len(v)] if key == "locks" else np.zeros(len(v)); uv = np.stack([(1024 + 8 + ((sd * 0.86 + ac * 0.10) % 1.0) * 496) / SW, (768 + 8 + al * 240) / SH], 1); nn2 = vnorm(v, f0)
                    if key == "locks": cn = v - self.V[self.off["hair"][0]:self.off["hair"][1]].mean(0); cn /= np.linalg.norm(cn, axis=1, keepdims=True); nn2 = nn2 * 0.45 + cn * 0.55; nn2 /= np.linalg.norm(nn2, axis=1, keepdims=True)
                    push(v, nn2, uv, f0, self.get(key, "w"), self.get(key, "shade"))
        v, f0 = self.get("eyes", "V").astype(np.float64), self.get("eyes", "F").astype(np.int64); huv = self.get("eyes", "uv").astype(np.float64); qx, qy = IRIS[c["eyes"]]; lu = huv[..., 0] * 2 - qx; lv = (1 - huv[..., 1]) * 2 - qy; u, f, uv = corner(v, f0, np.stack([(1536 + lu * 256) / SW, (768 + lv * 256) / SH], -1)); push(v[u], vnorm(v, f0)[u], uv, f, self.get("eyes", "w")[u])
        for s in "LR": _, _, V, N1, f, uv, j = hand[s]; push(V, N1, uv, f, -(self.get("hand" + s, "src")[j][:, None] + 1.0) * np.eye(17)[0], 1)      # hands take their weights straight from the body (marked by a negative number)
        self.s_mesh = {k: (np.concatenate(v) if k != "mv" else {a: np.concatenate(b2) for a, b2 in v.items()}) for k, v in M.items()}
    def full(self, m):
        """Weights on the whole skeleton, twist bones and fingers included."""
        import rig as R
        W, r = m["W"], R.Rig(self.name); hand = W[:, 0] < 0; out = np.zeros((len(W), len(R.NAMES))); mask = GB["skin"] & ~GB["head"]; out[hand] = R.FW[(-W[hand, 0] - 1).round().astype(int)]; out[~hand] = R.refine(np.maximum(W[~hand], 0), m["V"][~hand], r.V, mask); return out
    def save(self):
        g = Glb(); ms = []
        def four(W): j = np.argsort(-W, 1)[:, :4]; w = np.take_along_axis(W, j, 1); w = w / w.sum(1, keepdims=True); q = np.floor(w * 255 + 0.5).astype(int); q[:, 0] += 255 - q.sum(1); return j, np.clip(q, 0, 255)
        for nm, m, i in (("skin", self.s_mesh, 0), ("wear", self.w_mesh, 1)):
            a = self.ao(m["V"], m["N"], 56 if i else 40, 0.22 if i else 0.05); a = 0.38 + 0.62 * a ** 0.9; m["ao"] = a; col = np.concatenate([np.clip(a[:, None] * m.get("tint", 1.0), 0, 1) * np.ones((len(a), 3)), np.ones((len(a), 1))], 1); J, W = four(self.full(m)); ms.append(dict(V=m["V"], N=m["N"], uv=m["uv"], F=m["F"], c=col, J=J, W=W, name=nm, material=i, morphs=m.get("mv")))
        mats = [dict(name="skin", pbrMetallicRoughness=dict(metallicFactor=0, roughnessFactor=0.55)), dict(name="wear", doubleSided=True, pbrMetallicRoughness=dict(metallicFactor=0, roughnessFactor=0.9))]; b = self.b; import rig as R; r = R.Rig(self.name); np.savez_compressed(root / "build" / f"{self.name}_mesh.npz", joints=r.J, scale=float(b["scale"]), names=np.array(R.NAMES), **{f"{m['name']}_{k}": v for m in ms for k, v in m.items() if k in ("V", "N", "uv", "F", "c", "J", "W")}, **{f"morph_{k}": v for k, v in ms[0]["morphs"].items()}, wear_pid=self.w_mesh["pid"], wear_keys=np.array(self.keys))
        def put(a, nm, size=None, q=92): im = Image.fromarray((np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8)); im = im.resize(size, Image.LANCZOS) if size else im; im.save(out_t / f"{self.name}_{nm}.jpg", quality=q, subsampling=0)
        put(self.skin_c, "skin", q=94); put(self.skin_n, "skin_n", (1024, 512), 92); put(np.repeat(self.skin_r[..., None], 3, 2), "skin_r", (512, 256), 90); put(self.wear_c, "wear", q=92); put(self.wear_n, "wear_n", (1024, 1024), 92); put(self.wear_r, "wear_r", (512, 512), 90); own_colour(self.name); import dress; dress.write(self.name); return [len(m["F"]) for m in ms]
def own_colour(name):
    """The dress under apron, veil and hood gets its own colour (under.py), starting from the fresh picture."""
    import under
    (out_t / f"{name}_wear_first.jpg").unlink(missing_ok=True); under.mend(name)
def run(name):
    t = time.time(); b = Baker(name); t1 = time.time(); b.wear(); t2 = time.time(); b.skin(); t3 = time.time(); n = b.save(); print(f"{name}: {n[0]} + {n[1]} triangles, {b.cover * 100:.0f}% of the cloth photographed, match {[w.stat['after'] for w in b.views]}; views {t1 - t:.0f}s wear {t2 - t1:.0f}s skin {t3 - t2:.0f}s save {time.time() - t3:.0f}s", flush=True)
def repaint(name):
    """Only the pictures of the clothes again, on the mesh as it is."""
    b = Baker(name); b.wear()
    def put(a, nm, size=None, q=92): im = Image.fromarray((np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8)); im = im.resize(size, Image.LANCZOS) if size else im; im.save(out_t / f"{name}_{nm}.jpg", quality=q, subsampling=0)
    old = np.load(root / "build" / f"{name}_mesh.npz"); same = old["wear_uv"].shape == b.w_mesh["uv"].shape and np.abs(old["wear_uv"] - b.w_mesh["uv"]).max() < 1e-5
    if not same: print(f"{name}: the mesh came out differently, nothing written"); return
    put(b.wear_c, "wear"); put(b.wear_n, "wear_n", (1024, 1024)); put(b.wear_r, "wear_r", (512, 512), 90); own_colour(name); print(f"{name}: clothes painted again", flush=True)
def reskin(name):
    """Only the picture of skin and hair again, on the mesh as it is."""
    b = Baker(name); b.skin(); old = np.load(root / "build" / f"{name}_mesh.npz"); same = old["skin_uv"].shape == b.s_mesh["uv"].shape and np.abs(old["skin_uv"] - b.s_mesh["uv"]).max() < 1e-5
    if not same: print(f"{name}: the mesh came out differently, nothing written"); return
    Image.fromarray((np.clip(b.skin_c, 0, 1) * 255 + 0.5).astype(np.uint8)).save(out_t / f"{name}_skin.jpg", quality=94, subsampling=0); print(f"{name}: skin painted again", flush=True)
def reshape(name):
    """Only the shapes of the face again (faces.py), on the mesh as it is."""
    b = Baker(name); b.skin(); f = root / "build" / f"{name}_mesh.npz"; old = dict(np.load(f, allow_pickle=False)); same = old["skin_uv"].shape == b.s_mesh["uv"].shape and np.abs(old["skin_uv"] - b.s_mesh["uv"]).max() < 1e-5
    if not same: print(f"{name}: the mesh came out differently, nothing written"); return
    old.update({f"morph_{k}": v for k, v in b.s_mesh["mv"].items()}); np.savez_compressed(f, **old); print(f"{name}: " + ", ".join(f"{k} {np.linalg.norm(v, axis=1).max() * 1000:.1f} mm" for k, v in b.s_mesh["mv"].items()), flush=True)
if __name__ == "__main__":
    if sys.argv[1] == "--shapes": [reshape(n) for n in sys.argv[2:]]
    elif sys.argv[1] == "--paint": [repaint(n) for n in sys.argv[2:]]
    elif sys.argv[1] == "--skin": [reskin(n) for n in sys.argv[2:]]
    else:
        for n in sys.argv[1:]: run(n)

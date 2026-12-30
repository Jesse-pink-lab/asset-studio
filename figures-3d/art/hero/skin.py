"""One skin from the forehead to the fingertips: art/hero/tex/NAME_skin.jpg, _n.jpg, _r.jpg.

The earlier picture was put together from a portrait, a dressed figure and photographs of hands: three skins, with the light of three pictures in them, and on the neck a white collar and a green tunic.
Here every point of the picture is asked where on the body it lies. What is fine (pores, hairs, wrinkles, freckles) stays as it was photographed; what is wide (colour, light and shade) is painted anew:
one tone, and on top of it what sun, wind and work do to somebody who has worn a hat for thirty summers.
"""
import sys, time
import cv2, numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree
from kit import Who, art, ease, noise, older, unit
from tiles import OUT, normal, seamless
Image.MAX_IMAGE_PIXELS = None
# L, a, b: the tone, and how the places differ from it
TONE = dict(farmer3=dict(base=(60.0, 13.8, 19.8), burnt=(-3.5, 4.5, 1.0), nape=(-4.0, 1.2, 2.8), pale=(8.0, -4.5, -3.0), beard=(-5.0, -4.0, -5.0), hands=(-2.0, -1.8, -1.2), spots=1.0, dirt=.32))
def soft(a, s): return cv2.GaussianBlur(a.astype(np.float32), (0, 0), s)
def masked(a, m, s): w = soft(m, s) + 1e-4; return np.stack([soft(a[..., k] * m, s) / w for k in range(a.shape[2])], 2) if a.ndim == 3 else soft(a * m, s) / w
def paint(who, size=2048, own=.38):
    import face, raster
    hm = older("hair")
    t0 = time.time(); name, S, d = who.name, who.S, who.d; T = TONE[name]; src = np.asarray(Image.open(face.patch(name)["skin"]).convert("RGB")); h, w = size, size * 2; im = cv2.resize(src, (w, h), interpolation=cv2.INTER_CUBIC); V, N, uv, F = d["skin_V"].astype(np.float64) * S, d["skin_N"], d["skin_uv"].astype(np.float64), d["skin_F"]
    # ---- Where on the body does every point of the picture lie?
    H, GH = who.head, who.GH; D, near = cKDTree(H).query(V); onhead = D < 3e-5; locks = np.zeros(len(V), bool); P = np.load(art / "build" / f"{name}_parts.npz", allow_pickle=True)
    for k in ("locks", "eyes"): locks |= cKDTree(P[f"{k}/V"]).query(d["skin_V"])[0] < 1e-5
    locks &= ~((cKDTree(P["head/V"]).query(d["skin_V"])[0] < 1e-6)); inner = np.zeros(len(H), bool)
    for k in ("mouth_sock", "tongue", "gums", "teeth", "eyes"): inner |= GH[k]
    f = F[~locks[F].any(1) & ~(onhead[F].all(1) & inner[near[F]].all(1))]; tid, bar = raster.fill(uv[f] * [w, h], w, h); on = tid >= 0; idx = f[np.maximum(tid, 0)]; mix = lambda a: (a[idx] * bar[..., None]).sum(2) if a.ndim == 2 else (a[idx] * bar).sum(2)
    pos = mix(V).astype(np.float32); nor = unit(mix(N.astype(np.float64))).astype(np.float32); far, (iy, ix) = distance_transform_edt(~on, return_indices=True); pos, nor = pos[iy, ix], nor[iy, ix]; use = on | (far < 14); vert = lambda a: mix(np.where(onhead, a[near], 0).astype(np.float64)).astype(np.float32)[iy, ix]; reg = lambda *ks: sum(vert(GH[k].astype(float)) for k in ks)
    p_hair = np.clip(vert(hm.measure(who.face)[0].astype(float)), 0, 1); print(f"      laid out: {on.mean() * 100:.0f}% of {w} x {h} points lie on him, {time.time() - t0:.0f} s", flush=True)
    import codes
    Q, Cm, _ = face.head(name); shut = np.linalg.norm(Cm["blink"], axis=1); shut = np.where(GH["skin"], shut / shut[GH["skin"]].max(), 0); rims = np.concatenate([Q[i] for e in ("left_eye", "right_eye") for i in codes.rim(e)]); lidded, rimmed = vert(shut), vert(cKDTree(rims).query(Q)[0] * S)      # how far every place travels when the eye shuts, and how far it lies from the edge of the lid
    lab = cv2.cvtColor(im.astype(np.float32) / 255, cv2.COLOR_RGB2LAB); x, y, z = pos[..., 0], pos[..., 1], pos[..., 2]; hand = np.abs(x) > .36; jaw = who.J["head"][1]; neckz = who.J["neck"][2] + .012; behind = ease(.02, -.03, z - neckz)
    # ---- What the photographs may still say, and where they are wrong
    chroma = np.hypot(lab[..., 1], lab[..., 2]); hairy = np.clip(ease(.35, .65, p_hair) + ease(14, 8, chroma) * (y > jaw - .02) * ~hand, 0, 1); lips = np.clip(reg("upper_lip", "lower_lip"), 0, 1); line = 1.615 * behind + (1.492 - .10 * np.clip(np.abs(x) - .04, 0, .05)) * (1 - behind); neck = ease(line + .012, line - .012, y) * ~hand      # below this line: collar, tunic, blown-up blotches
    foreign = use * ~hand * ease(1.545, 1.525, y) * ((lab[..., 1] < 5.5) | ((lab[..., 0] > 72) & (chroma < 17))); foreign = cv2.dilate(foreign.astype(np.float32), np.ones((3, 3), np.uint8), iterations=int(9 * size / 1024)); neck = np.maximum(neck, soft(foreign, 5 * size / 1024))      # and whatever else is no skin
    # Behind and beside the head no camera looked: there the hair ends in single strokes instead of along a line
    q_ = hm.measure(who.face)[0]; deep = vert(cKDTree(H[GH["skin_exterior"] & (q_ < .45)]).query(H)[0])      # metres into the hair: it thins out over two fingers
    stroke = cv2.resize(noise(pos[::2, ::2] * [1, .20, 1], .0024, 21).astype(np.float32), (w, h)); hidden = ease(who.ear[2] + .006, who.ear[2] - .014, z) * ~hand; side_ = ease(who.ear[2] + .030, who.ear[2] + .004, z) * ease(who.ear_top + .004, who.ear_top - .016, y) * ~hand; hairy = hairy * (1 - hidden) * (1 - side_ * (1 - ease(.002, .020, deep + .0045 * stroke))) + hidden * .94 * ease(.001, .024, deep + .0045 * stroke) * (1 - neck * ease(.5, .1, p_hair))
    good = use * (1 - hairy) * (1 - lips) * (1 - neck) * (chroma > 9) * (lab[..., 0] > 22); low = masked(lab, good, size / 34); fine = lab - low; fine *= 1 - neck[..., None]
    # Fine detail for the neck: a piece of good skin from the side of his own neck, laid round it with its real size
    k = size / 1024; a, b, c, e = (int(q * k) for q in (152, 296, 578, 704)); bit = fine[c:e, a:b]; bit = seamless((bit - bit.min((0, 1))) / (np.ptp(bit, axis=(0, 1)) + 1e-6), over=int(34 * k), least=.55) * np.ptp(bit, axis=(0, 1)) + bit.min((0, 1)); bit = bit - bit.mean((0, 1)); r = 1700 * k; th = np.arctan2(x, z - neckz) * .065; wob = .004 * noise(pos[::4, ::4], .05, 3); wob = cv2.resize(wob.astype(np.float32), (w, h)); mx, my = ((th + wob) * r) % (bit.shape[1] - 1), ((y + wob) * r) % (bit.shape[0] - 1); laid = cv2.remap(bit.astype(np.float32), mx.astype(np.float32), my.astype(np.float32), cv2.INTER_LINEAR); laid[..., 0] = np.clip(laid[..., 0], -1.6, 2.6)      # pores and wrinkles, but not the stubble that grew on that piece
    fine += laid * neck[..., None] * .6
    # ---- The tone, and what the years have done
    n3 = lambda size_, seed: cv2.resize(noise(pos[::3, ::3], size_, seed).astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR); brim = (who.hat["base"] if hasattr(who, "hat") else who.ear_top) ; goal = np.zeros((h, w, 3), np.float32) + np.array(T["base"], np.float32); add = lambda v, m: goal.__iadd__(np.array(v, np.float32) * m[..., None])
    burn = np.clip(1.15 * reg("nose_region") + .85 * reg("left_zygomatic_region", "right_zygomatic_region") + .55 * reg("ears") + .35 * reg("left_infraorbital_region", "right_infraorbital_region") + .30 * reg("chin_region"), 0, 1.2); burn = soft(burn, 9 * k) * ~hand * (.85 + .25 * n3(.03, 5)); add(T["burnt"], burn)
    add(T["nape"], np.clip(neck * (behind * 1.0 + (1 - behind) * .45), 0, 1) * (.9 + .15 * n3(.03, 6))); add(T["pale"], ease(brim - .012, brim + .016, y) * (y > jaw)); beard = soft(np.clip(reg("chin_region", "upper_lip_region", "lower_lip_region", "left_parotid_region", "right_parotid_region") + .6 * reg("left_cheek_region", "right_cheek_region"), 0, 1), 10 * k) * ease(1.655, 1.625, y) * ease(1.505, 1.53, y); add(T["beard"], beard); add(T["hands"], hand.astype(np.float32)); add((-1.6, 1.0, .6), n3(.05, 8)); add((-.9, .7, .0), n3(.014, 9))
    mean = (low * good[..., None]).sum((0, 1)) / good.sum(); keep = np.clip(low - mean, [-11, -5, -5], [9, 6, 6]) * np.array([own, own * 1.2, own * .8]) * (1 - np.clip(neck + 0, 0, 1))[..., None]; skin = goal + keep
    # wrinkles deeper, spots of age, red threads in the cheeks, creases in the nape, dirt in the hands
    L = fine[..., 0] * (1 - .30 * hand); fine[..., 0] = np.where(L < 0, L * 1.18, L * .95); fine[..., 1:] *= .85; spot = ease(1.55, 2.1, n3(.0065, 11)) * ease(-.2, 1.0, n3(.045, 12)) * (ease(1.60, 1.66, y) + hand + .4 * neck) * T["spots"]; skin += spot[..., None] * np.array([-7.5, 1.5, 4.0]); thread = np.exp(-(n3(.0032, 13) / .13) ** 2) * ease(.25, .8, burn) * ease(-.3, .8, n3(.012, 14)); skin += thread[..., None] * np.array([-1.5, 4.5, -.5])
    u1, u2 = (np.arctan2(x, neckz - z) * .062) + .0035 * n3(.022, 15), y + .0035 * n3(.022, 16); crease = np.maximum(np.exp(-(((u1 * .55 + u2) / .0125 % 1 - .5) / .055) ** 2), np.exp(-(((u1 * .55 - u2) / .0135 % 1 - .5) / .055) ** 2)) * neck * behind * ease(1.44, 1.47, y) * (.55 + .3 * n3(.03, 17)).clip(0, 1); skin += crease[..., None] * np.array([-5.0, 1.0, 1.0]); grime = np.clip(ease(-2.5, -9, fine[..., 0]) * hand * 1.0 + crease * .5, 0, 1) * T["dirt"]; skin += grime[..., None] * np.array([-6.0, -2.0, 1.0])
    # The skin of the lids lies folded away while the eye is open, and the photograph had only shadow and lashes there: shut, the eye was a black hole
    m = np.clip(ease(.30, .62, lidded) * (1 - .82 * ease(.0011, .0003, rimmed)), 0, 1) * use; lids = goal + np.array([-6.0, 2.0, .5], np.float32) + (fine * .4); skin = skin * (1 - m[..., None]) + (lids - fine) * m[..., None]; hairy = hairy * (1 - m)
    # nails came with bits of a blue background; lips keep their own colour, a little drier
    nail = hand * ease(3, -4, lab[..., 2]); out = skin + fine; out = out * (1 - nail[..., None]) + np.array([66, 13, 14], np.float32) * nail[..., None]; lip = low * 0 + lab; lip = lip * .75 + np.array([50, 21, 17], np.float32) * .25 + np.array([-1, 0, 2.5], np.float32); m = lips[..., None]; out = out * (1 - m) + lip * m
    # hair and brows stay as photographed, in one range of colour: warm grey, nothing violet
    gy = lab.copy(); gy[..., 0] = np.where(hidden > .5, np.clip(lab[..., 0], 46, 53) + 6 * stroke, lab[..., 0]); gy[..., 1], gy[..., 2] = 1.6 + .10 * lab[..., 1] + .8 * hidden, 6.0 + .14 * lab[..., 2] + 4.5 * np.maximum(hidden, side_); m = hairy[..., None]; out = out * (1 - m) + gy * m; done = use & ~((np.arange(w)[None] >= w * 7 // 8) & (np.arange(h)[:, None] >= h * 3 // 4)); res = np.where(done[..., None], cv2.cvtColor(out.astype(np.float32), cv2.COLOR_LAB2RGB) * 255, im); res = np.clip(res + .5, 0, 255).astype(np.uint8)
    # ---- Relief and gloss
    g = np.random.default_rng(1); pore = soft(g.normal(size=(h, w)).astype(np.float32), 1.1 * k / 2); pore = pore / pore.std(); high = soft(fine[..., 0], .5 * k) - soft(fine[..., 0], 5 * k); high = np.clip(high, -9, 6) * (1 - .75 * hairy) * .11 + np.minimum(pore, .4) * .10 * (1 - hairy) * (.7 + .6 * burn) - crease * .55 - spot * 0; nm = normal(high * done, 1.0 * 2 / k); rough = .60 - .10 * np.clip(burn, 0, 1) - .05 * reg("forehead_region").clip(0, 1) + .05 * beard + .04 * hand + .08 * hairy - .14 * lips; rg = np.stack([np.ones_like(rough), np.clip(rough, .3, .9), np.zeros_like(rough)], 2)
    OUT.mkdir(exist_ok=True); Image.fromarray(res).save(OUT / f"{name}_skin.jpg", quality=93, subsampling=0); Image.fromarray((nm * 255 + .5).astype(np.uint8)).save(OUT / f"{name}_skin_n.jpg", quality=92, subsampling=0); Image.fromarray((cv2.resize(rg.astype(np.float32), (w // 4, h // 4), interpolation=cv2.INTER_AREA) * 255 + .5).astype(np.uint8)).save(OUT / f"{name}_skin_r.jpg", quality=92, subsampling=0)
    q = cv2.cvtColor(res.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    for n_, m_ in (("forehead", reg("forehead_region") > .8), ("cheek", reg("left_cheek_region") > .8), ("nose", reg("nose_region") > .8), ("neck in front", (neck > .9) & (behind < .1)), ("nape", (neck > .9) & (behind > .9)), ("hands", hand & on)): m_ = m_ & (hairy < .2); print(f"      {n_:14} L {np.median(q[m_, 0]):4.0f}  a {np.median(q[m_, 1]):4.0f}  b {np.median(q[m_, 2]):4.0f}")
    print(f"      painted in {time.time() - t0:.0f} s")
if __name__ == "__main__":
    import hat
    who = Who(sys.argv[1]); hat.hat(who); paint(who, int(sys.argv[2]) if len(sys.argv) > 2 else 2048)

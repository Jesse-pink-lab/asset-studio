"""What each villager wears. Heights are for the 1.70 m rest figure; colours are linear RGB for the studio render that gets repainted."""
LONG = [(0, 0.068), (0.25, 0.069), (0.5, 0.061), (0.8, 0.051), (1.1, 0.044)]
SLIM = [(0, 0.060), (0.25, 0.060), (0.5, 0.053), (0.8, 0.045), (1.1, 0.040)]
WIDE = [(0, 0.074), (0.25, 0.080), (0.5, 0.088), (0.8, 0.106), (1.1, 0.124)]
TUNIC = dict(hem=0.50, wide=0.300, deep=0.270, belt=1.02, sleeve=LONG, cuff=1.04, tight=0.036, push=0.045, neck=(0.088, 0.062, 0.082), ease=0.022, top=0.010, full=0.012)
GOWN = dict(hem=0.150, wide=0.430, deep=0.400, belt=1.055, cinch=None, sleeve=SLIM, cuff=1.03, tight=0.033, push=0.040, neck=(0.110, 0.066, 0.112), ease=0.011, top=0.007, full=0.006)
HABIT = dict(hem=0.110, wide=0.370, deep=0.350, belt=1.00, sleeve=WIDE, cuff=0.98, neck=(0.090, 0.066, 0.080), ease=0.024, top=0.013, full=0.028)
def of(base, **k): return {**base, **k}
LINEN, SMOCK, OATMEAL = (0.62, 0.58, 0.49), (0.66, 0.62, 0.54), (0.46, 0.38, 0.26)
BROWN, DARK, TAN = (0.13, 0.065, 0.032), (0.05, 0.030, 0.020), (0.24, 0.125, 0.058)
WEAR = {
    "miller": dict(main=of(TUNIC, hem=0.47, wide=0.33, deep=0.31, cuff=0.84, tight=0.043, push=0.03, color=OATMEAL),
        steps=[("collar", dict(color=SMOCK)), ("apron", dict(color=LINEN, end=0.42, spread=0.25)), ("coif", dict(color=SMOCK)), ("legs", dict(color=(0.16, 0.10, 0.06), top=0.62)), ("shoes", dict(color=BROWN)), ("bare", dict(sleeve=0.74, neck_low=1.34))]),
    "smith": dict(main=of(TUNIC, hem=0.52, cuff=0.40, tight=None, color=(0.075, 0.058, 0.047)),
        steps=[("collar", dict(color=(0.40, 0.36, 0.30))), ("roll", dict(color=(0.075, 0.058, 0.047), at=0.385)), ("apron", dict(color=(0.15, 0.085, 0.045), end=0.36, spread=0.27, bib=(1.27, 0.118), rough=0.65)), ("legs", dict(color=(0.055, 0.045, 0.040), top=0.66)), ("shoes", dict(color=DARK, height=0.20)), ("hair", dict(long=0.030, strands=900)), ("bare", dict(sleeve=0.30, neck_low=1.34))]),
    "farmer": dict(main=of(TUNIC, color=(0.105, 0.125, 0.045)),
        steps=[("collar", dict(color=SMOCK)), ("belt", dict(color=BROWN)), ("purse", dict(color=TAN, at=-0.95)), ("legs", dict(color=(0.27, 0.155, 0.055), top=0.64)), ("shoes", dict(color=BROWN)), ("hair", dict(under=0.016)), ("hat", dict(color=(0.55, 0.40, 0.17))), ("bare", dict(sleeve=0.92, neck_low=1.34))]),
    "carter": dict(main=of(TUNIC, hem=0.45, wide=0.32, deep=0.29, color=(0.060, 0.090, 0.130)),
        steps=[("belt", dict(color=DARK, wide=0.036)), ("purse", dict(color=BROWN, at=0.90)), ("cowl", dict(color=(0.24, 0.070, 0.035))), ("legs", dict(color=(0.15, 0.14, 0.125), top=0.60)), ("shoes", dict(color=TAN, height=0.255, loose=0.008)), ("hair", {}), ("bare", dict(sleeve=0.92, neck_low=1.36))]),
    "monk": dict(main=of(HABIT, color=(0.060, 0.044, 0.034)),
        steps=[("belt", dict(color=(0.50, 0.43, 0.30), cord=True, tail=0.42, buckle=False)), ("cowl", dict(color=(0.055, 0.040, 0.031), drop=0.20, tall=0.29, wide=0.158)), ("legs", dict(color=(0.10, 0.08, 0.06), top=0.34)), ("shoes", dict(color=DARK, height=0.11)), ("hair", dict(long=0.036)), ("bare", dict(sleeve=0.82, neck_low=1.36))]),
    "woman": dict(main=of(GOWN, color=(0.060, 0.115, 0.200)),
        steps=[("collar", dict(color=SMOCK, neck=(0.092, 0.058, 0.090))), ("apron", dict(color=LINEN, end=0.24, spread=0.27)), ("legs", dict(color=(0.30, 0.27, 0.22), top=0.32)), ("shoes", dict(color=BROWN, height=0.10)), ("veil", dict(color=SMOCK)), ("bare", dict(sleeve=0.92, neck_low=1.27))]),
    "maid": dict(main=of(GOWN, neck=(0.118, 0.070, 0.125), color=(0.270, 0.045, 0.035)),
        steps=[("collar", dict(color=SMOCK, neck=(0.100, 0.060, 0.103))), ("apron", dict(color=(0.52, 0.45, 0.34), end=0.27, spread=0.25)), ("legs", dict(color=(0.30, 0.27, 0.22), top=0.32)), ("shoes", dict(color=TAN, height=0.10)), ("hair", dict(bun=True)), ("bare", dict(sleeve=0.92, neck_low=1.27))]),
    "goodwife": dict(main=of(GOWN, wide=0.45, deep=0.42, full=0.012, color=(0.110, 0.060, 0.065)),
        steps=[("belt", dict(color=DARK, wide=0.020, y=1.045, tail=0.16)), ("purse", dict(color=BROWN, at=1.0)), ("legs", dict(color=(0.30, 0.27, 0.22), top=0.32)), ("shoes", dict(color=DARK, height=0.10)), ("wimple", dict(color=SMOCK)), ("veil", dict(color=(0.60, 0.57, 0.51), across=0.90, deep=0.64)), ("bare", dict(sleeve=0.92, neck_low=1.32))]),
    "boy": dict(main=of(TUNIC, hem=0.56, wide=0.27, deep=0.24, sleeve=SLIM, tight=0.033, color=(0.360, 0.215, 0.050)),
        steps=[("collar", dict(color=SMOCK)), ("belt", dict(color=BROWN, wide=0.024)), ("legs", dict(color=(0.13, 0.095, 0.070), top=0.70)), ("shoes", dict(color=BROWN)), ("hair", dict(long=0.050, strands=900)), ("bare", dict(sleeve=0.92, neck_low=1.34))]),
    "girl": dict(main=of(GOWN, hem=0.22, wide=0.36, deep=0.34, full=0.008, neck=(0.100, 0.064, 0.096), color=(0.245, 0.105, 0.040)),
        steps=[("collar", dict(color=SMOCK, neck=(0.080, 0.056, 0.078))), ("belt", dict(color=TAN, wide=0.018, y=1.07, tail=0.22)), ("legs", dict(color=(0.42, 0.37, 0.29), top=0.44)), ("shoes", dict(color=BROWN, height=0.11)), ("hair", dict(bun=True)), ("bare", dict(sleeve=0.92, neck_low=1.28))]),
}

from cast import COUSINS, ORDERED
for _n, _o in ORDERED.items(): WEAR[_n] = dict(main=of({"TUNIC": TUNIC, "GOWN": GOWN, "HABIT": HABIT}[_o.get("cut", "TUNIC")], **{k: tuple(v) if isinstance(v, list) else v for k, v in _o["main"].items()}), steps=[(k, {a: tuple(b) if isinstance(b, list) else b for a, b in v.items()}) for k, v in _o["steps"]])
for _n, _c in COUSINS.items():
    _b = WEAR[_c["base"]]; WEAR[_n] = dict(main=_b["main"], steps=[(k, {a: b for a, b in v.items() if not (k == "hair" and a == "under" and "hat" in _c.get("drop", ()))}) for k, v in _b["steps"] if k not in _c.get("drop", ())])

def tucked_up(name, d):
    """Points and normals of the clothes in NAME_mesh.npz as they are worn. A gown sank to the ground under its own weight when it was draped, and whoever wore it seemed to glide,
    because no foot was ever seen. Women at work tucked it up; here the skirt slides up until its hem is where WEAR has it, and the cloth keeps its pattern and its points."""
    import numpy as np
    V, N = d["wear_V"].astype(np.float32).copy(), d["wear_N"].astype(np.float32).copy(); g = WEAR[name]["main"]; keys = [str(k) for k in d["wear_keys"]]; m = d["wear_pid"] == keys.index("main"); top, hem, low = g.get("belt", 1.0) - .02, .145 if name == "monk" else g["hem"], float(V[m, 1].min())
    if hem > .3 or low > hem - .04: return V, N
    k = (top - hem) / (top - low); on = (m | np.isin(d["wear_pid"], [i for i, q in enumerate(keys) if q == "apron"])) & (V[:, 1] < top); V[on, 1] = top - (top - V[on, 1]) * k; N[on, 1] /= k; N[on] /= np.linalg.norm(N[on], axis=1, keepdims=True) + 1e-9; return V, N

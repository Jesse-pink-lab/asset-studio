"""His broad smile in the portrait, said in the sixteen movements the model has: which mixture comes nearest to what the fit found there. -> crew/build/grin.json"""
import sys, json; from pathlib import Path; import numpy as np
here = Path(__file__).resolve().parent; root = here.parent; sys.path[:0] = [str(here), str(root / "art")]
import visage, man; from body import H as HM, GH; from fit import D, S; from scipy.optimize import lsq_linear
f = np.load(root / "art/fit/rescuer.npz"); C = visage.moves(); rest = np.median(f["expression"], 0); names = [k for k in C if k not in ("blink", "blinkL", "blinkR")]
k = np.nonzero((GH["hockey_mask"] | GH["upper_lip"] | GH["lower_lip"]) & GH["skin_exterior"])[0]; A = np.stack([C[n][k].ravel() for n in names], 1).astype(np.float64)
for i, view in enumerate(("front", "portrait", "side")):
    b = (np.tensordot(f["expression"][i] - rest, HM["expression_basis"], 1) @ D["R"].T * S)[k].ravel(); r = lsq_linear(A, b, bounds=(-.35, 1.35)); out = {n: round(float(x), 3) for n, x in zip(names, r.x) if abs(x) > .02}; print(view, out, "| moved on average", round(float(np.linalg.norm(b.reshape(-1, 3), axis=1).mean()) * 1000, 2), "mm, left over", round(float(np.linalg.norm((A @ r.x - b).reshape(-1, 3), axis=1).mean()) * 1000, 2), "mm")
    if view == "portrait": out.update(squint=0.56, lip=-0.14, browL=0.05, browR=0.1, smileL=0.64, smileR=0.5, jaw=.68, down=0.06, frown=-0.12, browIn=0.0, sad=0.0); (here / "build/grin.json").write_text(json.dumps(out))      # lids and brows by eye: the fit has few marks there, and a broad smile narrows the eyes

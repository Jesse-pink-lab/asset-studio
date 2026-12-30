"""Does the skirt stay under the belt? python art/hero/belt_check.py FILE.glb
Measured in the finished file, picture by picture: bones, weights and shapes as the game puts them together. How far cloth above the lower edge of the belt stands out beyond its outer side (millimetres)."""
import sys
import numpy as np
import drapery
from girdle import GIRDLE
from scipy.spatial.transform import Rotation
from whole import File
def look(f, name="farmer3"):
    F = File(f); g = F.g; nodes = g["nodes"]; joints = g["skins"][0]["joints"]; S = next(n["scale"][0] for n in nodes if n.get("name") == "figure"); up = {c: i for i, q in enumerate(nodes) for c in q.get("children", [])}; ibm = F.get(g["skins"][0]["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1); cut = drapery.CUT[name]; a, b, z = GIRDLE[name]["ring"]; hips = next(j for j in joints if nodes[j]["name"] == "hips"); bad = 0
    for an in g["animations"]:
        mesh = next((m for m in g["meshes"] if m["name"] == "skirt_" + an["name"]), None)
        if mesh is None: continue
        rot, tra, wt = {}, {}, None
        for c in an["channels"]:
            v = F.get(an["samplers"][c["sampler"]]["output"]); p = c["target"]["path"]; n = c["target"]["node"]
            if p == "rotation": rot[n] = v
            elif p == "translation": tra[n] = v
            elif nodes[n]["name"] == mesh["name"]: wt = v
        T = len(tra[hips]); G = {}
        for j in joints:      # parents come before their children
            M = np.tile(np.eye(4), (T, 1, 1)); M[:, :3, 3] = tra.get(j, np.array(nodes[j].get("translation", [0, 0, 0]))[None]); M[:, :3, :3] = Rotation.from_quat(rot[j]).as_matrix() if j in rot else np.eye(3); G[j] = G[up[j]] @ M if up[j] in G else M
        p = mesh["primitives"][0]; at = {k: F.get(i) for k, i in p["attributes"].items()}; k = 4 * 145; V = at["POSITION"][:k].astype(float); D = np.stack([F.get(t["POSITION"])[:k] for t in p["targets"]]).astype(float); W = wt.reshape(T, len(D)); X = V[None] + np.einsum("tk,knc->tnc", W, D); A = np.stack([G[j] @ ibm[i] for i, j in enumerate(joints)], 1); J, w = at["JOINTS_0"][:k], at["WEIGHTS_0"][:k] / 255.0; M = np.einsum("nk,tnkij->tnij", w, A[:, J]); Y = np.einsum("tnij,tnj->tni", M[..., :3, :3], X) + M[..., :3, 3]
        H = np.linalg.inv(G[hips]) ; L = (np.einsum("tij,tnj->tni", H[:, :3, :3], Y) + H[:, None, :3, 3] + np.array(nodes[hips]["translation"])) * S; on = L[..., 1] > cut["belt"] - cut["high"] / 2 + .001; r = np.hypot(L[..., 0] / (a + .0021), (L[..., 2] - z) / (b + .0021)); out = np.where(on, (r - 1) * np.hypot(L[..., 0], L[..., 2] - z), -1).max(1) * 1000; bad += out.max() > .3; print(f"{an['name']}: worst picture {out.max():.1f} mm, a usual one {np.median(out):.1f} mm")
    print("belt free" if not bad else "THE SKIRT COVERS THE BELT"); return not bad
if __name__ == "__main__": sys.exit(0 if look(sys.argv[1]) else 1)

"""Checks by numbers. Every rule here was once a fault that somebody saw; `why` says which one, so that it cannot come back.

A rule returns what was measured and what is wanted. An order may ask for more under "expect", for example {"triangles": 9000}.
"""
import json, struct, sys
from pathlib import Path
import numpy as np
here = Path(__file__).resolve().parent; root = here.parent; sys.path[:0] = [str(here), str(root / "art"), str(root / "art/motion")]

def rule(name, ok, value, want, why=""): return dict(name=name, ok=bool(ok), value=value, want=want, why=why)
def glb(path):
    """The description inside a model file."""
    raw = open(path, "rb").read(); return json.loads(raw[20:20 + struct.unpack("<I", raw[12:16])[0]]), len(raw)

def kept(job, model):
    """How far the finished light model strays from the full solid, as a share of its size: the 98th percentile both ways."""
    import trimesh
    from scipy.spatial import cKDTree
    raw = open(root / model, "rb").read(); n = struct.unpack("<I", raw[12:16])[0]; j = json.loads(raw[20:20 + n]); d = np.load(job.dir / "thing.npz"); V, F = d["V"].astype(float), d["F"].astype(int); size = np.ptp(V, 0).max(); P, Q = [], []; k = 0
    def acc(i):
        a = j["accessors"][i]; b = j["bufferViews"][a["bufferView"]]; t = {5126: np.float32, 5125: np.uint32, 5123: np.uint16}[a["componentType"]]; c = {"SCALAR": 1, "VEC3": 3}[a["type"]]; return np.frombuffer(raw, t, a["count"] * c, 28 + n + b.get("byteOffset", 0) + a.get("byteOffset", 0)).reshape(-1, c)
    for m in j["meshes"]:
        for q in m["primitives"]: v = acc(q["attributes"]["POSITION"]).astype(float); P.append(v); Q.append(acc(q["indices"]).reshape(-1, 3).astype(int) + k); k += len(v)
    np.random.seed(0); light = trimesh.sample.sample_surface(trimesh.Trimesh(np.concatenate(P), np.concatenate(Q), process=False), 60000)[0]; full = trimesh.sample.sample_surface(trimesh.Trimesh(V, F, process=False), 60000)[0]; return round(float(max(np.percentile(cKDTree(light).query(full)[0], 98), np.percentile(cKDTree(full).query(light)[0], 98)) / size), 4)

def looks(job):
    """What holds for everything that came out of a photograph."""
    o, out = job.order, []; s = job.fact("settle"); built = "parts" in o      # built from parts: more of it lies hidden behind other parts, and it may have more triangles
    if "model" in o: b = job.fact("bake"); return [rule("paint sits on the shape", min(b["match"].values()) >= 0.93, min(b["match"].values()), "0.93 or more", "colour that ran over the edge"), rule("neither black nor burnt out", 0.08 <= b["bright"] <= 0.88, b["bright"], "0.08 to 0.88"), rule("small file", b["megabytes"] < 9, b["megabytes"], "under 9 MB")]
    d = np.load(job.dir / "thing.npz"); import studio; f = round(studio.likeness(job.dir / "picture.png", d["V"], d["F"])[0], 3); out += [] if "box" in o else [rule("solid matches the photograph", f >= 0.86, f, "0.86 or more", "a solid that guessed the wrong shape")]
    if "like" in o: out.append(rule("takes the old one's place", s["agrees"] >= 0.80, s["agrees"], "0.80 or more", "a tool that lay beside the hand after it was replaced"))
    axis, want = (0, s["size"][0]) if "like" in o else next(((i, o[k]) for i, k in ((1, "height"), (0, "width"), (2, "depth")) if k in o), (None, o.get("longest"))); have = s["size"][axis] if axis is not None else max(s["size"]); out.append(rule("real size", abs(have - want) < (0.06 if built else 0.01) * want + 0.002, have, want, "things that were too big for the hand that holds them")); out.append(rule("closed all round", s["open_edges"] == 0, s["open_edges"], 0, "holes one could look through"))
    b = job.fact("bake") or {}
    if b and job.kind == "object": k = kept(job, b["model"]); out.append(rule("simple model keeps the form", k <= 0.02, k, "within 0.02 of its size", "an apple that came out as a flat shard"))
    if b:
        fit = b["match"]; side = min(v for k, v in fit.items() if k in ("front", "back", "left", "right")); lost = [k for k, v in fit.items() if v < 0.93]; out.append(rule("paint sits on the shape", side >= 0.95 and len(lost) < 2, f"{side}" + (f", {lost[0]} left out" if lost else ""), "0.95 or more from the four sides, at most one other picture left out", "colour that ran over the edge")); out.append(rule("surface seen by a camera", b["seen"] >= (0.28 if built else 0.5 if o.get("hollow") else 0.62), b["seen"], "0.62, hollow things 0.5, built things 0.28", "smeared undersides")); out.append(rule("neither black nor burnt out", 0.08 <= b["bright"] <= 0.88, b["bright"], "0.08 to 0.88", "fruit that looked black under the awning")); top = (o.get("expect") or {}).get("triangles", o.get("triangles", 34000 if built else 6000)) * 1.06; out.append(rule("light enough", b["triangles"] <= top, b["triangles"], int(top), "a scene that dropped below 60 pictures a second")); out.append(rule("small file", b["megabytes"] < 9, b["megabytes"], "under 9 MB"))
    return out
def stands(job):
    """Would it fall over? The balance point has to lie over the part that touches the ground."""
    from scipy.spatial import ConvexHull
    d = np.load(job.dir / "thing.npz"); V = d["V"].astype(float); foot = V[V[:, 1] < 0.014 * np.ptp(V, 0).max()][:, [0, 2]]; mid = np.array(job.fact("body", "at"))[[0, 2]]
    if len(foot) < 3: return rule("stands by itself", False, "touches in a point", "a base")
    try: h = ConvexHull(foot); inside = -(h.equations[:, :2] @ mid + h.equations[:, 2]).max()
    except Exception: return rule("stands by itself", False, "no base", "a base")
    return rule("stands by itself", inside > 0, f"balance point {inside * 100:.1f} cm inside the base", "inside", "things that leaned or balanced on a corner")
def weighs(job):
    b = job.fact("body"); lo, hi = 0.02 * b["full"], 1.05 * b["full"]; return rule("believable weight", lo <= b["weight"] <= hi, f"{b['weight']} kg", f"{lo:.2f} to {hi:.2f} kg for that much {job.order.get('matter', 'oak')}", "a full barrel that flew like a ball")
def moves(job):
    """Movements: hands on the tool, feet still, no jump at the end. The measuring is done by art/motion/check.py."""
    import subprocess
    o = job.order; r = subprocess.run([sys.executable, "art/motion/check.py", f"{o['who']}@{o['job']}"], cwd=root, capture_output=True, text=True); text = (r.stdout + r.stderr).strip(); good = "nothing stands out" in text; return [rule("hands, feet, balance and loop", good, text.splitlines()[-1][:160] if text else "no answer", "nothing stands out", "hands beside the tool, sliding feet, a jump when the loop starts again")]
def run(job):
    if job.kind == "object": return looks(job) + ([stands(job)] if job.order.get("stands", True) and "model" not in job.order and "like" not in job.order else []) + ([weighs(job)] if "model" not in job.order and "like" not in job.order else [])
    if job.kind == "movement": return moves(job)
    if job.kind == "animal": import animals; return looks(job) + animals.checks(job, rule)
    if job.kind == "person": import people; return people.checks(job, rule)
    return []

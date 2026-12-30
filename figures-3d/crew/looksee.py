"""Which piece of the finished model is seen at a place of a picture (rest pose). from looksee import Model, ray"""
import json, struct; from pathlib import Path; import numpy as np, trimesh
here = Path(__file__).resolve().parent
class Model:
    def __init__(s, f=here / "play/assets/rescuer.glb", skip=("shade", "hair", "fuzz")):
        b = open(f, "rb").read(); n = struct.unpack("<I", b[12:16])[0]; j = json.loads(b[20:20 + n]); B = b[28 + n:]; s.M = {}
        def acc(i): a = j["accessors"][i]; v = j["bufferViews"][a["bufferView"]]; t = {5126: np.float32, 5125: np.uint32, 5123: np.uint16}[a["componentType"]]; k = {"SCALAR": 1, "VEC3": 3}[a["type"]]; return np.frombuffer(B, t, a["count"] * k, v.get("byteOffset", 0) + a.get("byteOffset", 0)).reshape(-1, k)
        for m in j["meshes"]:
            if m["name"] in skip: continue
            p = m["primitives"][0]; s.M[m["name"]] = (acc(p["attributes"]["POSITION"]).astype(float), acc(p["indices"]).reshape(-1, 3).astype(int))
        s.names = list(s.M); o = np.cumsum([0] + [len(v) for v, _ in s.M.values()]); s.V = np.concatenate([v for v, _ in s.M.values()]); s.F = np.concatenate([f + k for (_, f), k in zip(s.M.values(), o)]); s.of = np.repeat(np.arange(len(s.M)), [len(f) for _, f in s.M.values()]); s.r = trimesh.ray.ray_pyembree.RayMeshIntersector(trimesh.Trimesh(s.V, s.F, process=False))
    def hit(s, o, w): loc, ri, ti = s.r.intersects_location(np.atleast_2d(o), np.atleast_2d(w), multiple_hits=False); out = [None] * len(np.atleast_2d(o)); [out.__setitem__(i, (s.names[s.of[t]], p)) for i, t, p in zip(ri, ti, loc)]; return out
def ray(az, el, d, at, fov, px, py, n=760):
    a, e = np.radians(az), np.radians(el); D = np.array([np.sin(a) * np.cos(e), np.sin(e), np.cos(a) * np.cos(e)]); x = np.array([np.cos(a), 0, -np.sin(a)]); u = np.cross(D, x); f = n / 2 / np.tan(np.radians(fov / 2)); w = (px - n / 2) / f * x - (py - n / 2) / f * u - D; return np.array(at) + D * d, w / np.linalg.norm(w)

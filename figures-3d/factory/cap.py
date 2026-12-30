"""Closes the small open ends of a finished model, for example the two tied ends of a sack, through which one saw the sky.

third_party/venv/Scripts/python.exe factory/cap.py assets/models/things/held_sack.glb ...      (does nothing where nothing is open; the bake station calls it for every object)

Each open ring gets a shallow funnel in the colour of its own rim, darker towards the middle like a gathered neck of cloth.
"""
import json, struct, sys
from pathlib import Path
import numpy as np
KIND = {5126: np.float32, 5123: np.uint16, 5125: np.uint32, 5121: np.uint8}; WIDE = dict(SCALAR=1, VEC2=2, VEC3=3, VEC4=4)


def close(path, widest=.18):
    """Rings wider than `widest` metres are openings that are meant to be there (a barrel, a bucket). Returns how many were closed."""
    b = Path(path).read_bytes(); n = struct.unpack("<I", b[12:16])[0]; j = json.loads(b[20:20 + n]); raw = bytearray(b[28 + n:]); done = 0
    def get(i):
        a = j["accessors"][i]; v = j["bufferViews"][a["bufferView"]]; t, w = KIND[a["componentType"]], WIDE[a["type"]]; at = v.get("byteOffset", 0) + a.get("byteOffset", 0); step = v.get("byteStride", 0)
        if step and step != w * t().nbytes: return np.stack([np.frombuffer(raw, t, w, at + k * step) for k in range(a["count"])])
        return np.frombuffer(raw, t, a["count"] * w, at).reshape(a["count"], w).copy()
    def put(x, i, index=False):
        a = dict(j["accessors"][i]); raw.extend(b"\0" * (-len(raw) % 4)); j["bufferViews"].append(dict(buffer=0, byteOffset=len(raw), byteLength=x.nbytes, target=34963 if index else 34962)); raw.extend(x.tobytes()); a.update(bufferView=len(j["bufferViews"]) - 1, byteOffset=0, count=len(x))
        if "min" in a: a["min"], a["max"] = [float(q) for q in np.atleast_2d(x).min(0)], [float(q) for q in np.atleast_2d(x).max(0)]
        j["accessors"].append(a); return len(j["accessors"]) - 1
    for m in j["meshes"]:
        for p in m["primitives"]:
            at = p["attributes"]; V = get(at["POSITION"]); F = get(p["indices"]).reshape(-1, 3).astype(np.int64); same = np.unique(np.round(V / 2e-5).astype(np.int64), axis=0, return_inverse=True)[1].ravel(); S = same[F]; S_ok = (S[:, 0] != S[:, 1]) & (S[:, 1] != S[:, 2]) & (S[:, 2] != S[:, 0]); e = np.concatenate([S[S_ok][:, q] for q in ([0, 1], [1, 2], [2, 0])]); src = np.concatenate([F[S_ok][:, q] for q in ([0, 1], [1, 2], [2, 0])]); have = set(map(tuple, e)); open_ = {a: (c, k) for k, (a, c) in enumerate(map(tuple, e)) if (c, a) not in have}
            rings = []
            while open_:
                a = next(iter(open_)); ring = []
                while a in open_: c, k = open_.pop(a); ring.append(k); a = c
                if len(ring) > 2: rings.append(ring)
            more = {k: [] for k in at}; faces = []; count = len(V); data = {k: get(i) for k, i in at.items()}; whole = V.mean(0)
            for ring in rings:
                P = V[src[ring, 0]]; mid = P.mean(0)
                if np.linalg.norm(P - mid, axis=1).max() * 2 > widest: continue
                into = whole - mid; into /= np.linalg.norm(into) + 1e-9; low = mid + into * np.linalg.norm(P - mid, axis=1).mean() * .55; done += 1
                for k in ring:
                    a, c = src[k]; tri = np.stack([V[c], V[a], low]); nn = np.cross(tri[1] - tri[0], tri[2] - tri[0]); nn /= np.linalg.norm(nn) + 1e-12
                    for name in at:
                        d = data[name]
                        if name == "POSITION": q = tri
                        elif name == "NORMAL": q = np.stack([nn] * 3)
                        elif name.startswith("COLOR"): top = d[a].astype(float); q = np.stack([top * [.8] * d.shape[1], top * .8, top * .3]) if d.shape[1] == 3 else np.stack([np.r_[top[:3] * w, top[3:]] for w in (.8, .8, .3)])
                        else: q = np.stack([d[a]] * 3)      # one spot of the rim's own cloth: the ring may cross a seam of the pattern
                        more[name].append(q.astype(d.dtype))
                    faces.append([count, count + 1, count + 2]); count += 3
            if not faces: continue
            for name, i in list(at.items()): at[name] = put(np.concatenate([data[name], *more[name]]), i)
            t = np.uint16 if count < 65535 else np.uint32; k = put(np.concatenate([F.ravel(), np.array(faces).ravel()]).astype(t), p["indices"], True); j["accessors"][k]["componentType"] = 5123 if t is np.uint16 else 5125; p["indices"] = k
    if done:
        raw.extend(b"\0" * (-len(raw) % 4)); j["buffers"][0]["byteLength"] = len(raw); s = json.dumps(j, separators=(",", ":")).encode(); s += b" " * (-len(s) % 4); Path(path).write_bytes(struct.pack("<4sII", b"glTF", 2, 28 + len(s) + len(raw)) + struct.pack("<I4s", len(s), b"JSON") + s + struct.pack("<I4s", len(raw), b"BIN\0") + bytes(raw))
    return done


if __name__ == "__main__":
    for f in sys.argv[1:]: print(f, "closed", close(f), "open ends")

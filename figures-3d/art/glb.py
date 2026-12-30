"""Writes a skinned, morphing, animated GLB. Meshes share one skeleton; textures stay outside the file."""
import json, struct
import numpy as np
class Glb:
    def __init__(self): self.bin = bytearray(); self.views, self.acc, self.shared = [], [], {}
    def put(self, a, target=None, kind=None, norm=False, bounds=False):
        a = np.ascontiguousarray(a); self.bin += b"\0" * (-len(self.bin) % 4); v = dict(buffer=0, byteOffset=len(self.bin), byteLength=a.nbytes)
        if target: v["target"] = target
        self.bin += a.tobytes(); self.views.append(v); ct = {"float32": 5126, "uint32": 5125, "uint16": 5123, "uint8": 5121}[a.dtype.name]; k = kind or {1: "SCALAR", 2: "VEC2", 3: "VEC3", 4: "VEC4"}[1 if a.ndim == 1 else a.shape[1]]
        x = dict(bufferView=len(self.views) - 1, componentType=ct, count=len(a), type=k)
        if norm: x["normalized"] = True
        if bounds: x["min"], x["max"] = [float(q) for q in a.min(0).ravel()], [float(q) for q in a.max(0).ravel()]
        self.acc.append(x); return len(self.acc) - 1
    def mesh(self, m):
        """m: V, N, uv, F, and optionally c (0-1 RGBA), J, W, morphs {name: offsets}, name, material"""
        if m.get("share") in self.shared: at, faces = self.shared[m["share"]]; at = dict(at)
        else: at, faces = self.points(m)
        if m.get("share"): self.shared[m["share"]] = (dict(at), faces)
        if m.get("fewer") is not None:      # the same points with some faces left out
            key = (m.get("share"), len(m["fewer"]))
            if key not in self.shared: self.shared[key] = self.put(np.asarray(m["fewer"]).astype(np.uint32).ravel(), 34963)
            faces = self.shared[key]
        p = dict(attributes=at, indices=faces, material=m["material"]); out = dict(name=m["name"], primitives=[p])
        if m.get("morphs"): p["targets"] = [dict(POSITION=self.put(d.astype(np.float32), 34962, bounds=True)) for d in m["morphs"].values()]; out["extras"] = dict(targetNames=list(m["morphs"]))
        if m.get("morph_normals"): [q.update(NORMAL=self.put(d.astype(np.float32), 34962)) for q, d in zip(p["targets"], m["morph_normals"].values())]; out["weights"] = [0.0] * len(m["morphs"])
        return out
    def points(self, m):
        at = dict(POSITION=self.put(m["V"].astype(np.float32), 34962, bounds=True), NORMAL=self.put(m["N"].astype(np.float32), 34962), TEXCOORD_0=self.put(m["uv"].astype(np.float32), 34962))
        if "c" in m: at["COLOR_0"] = self.put((np.clip(m["c"], 0, 1) * 255 + 0.5).astype(np.uint8), 34962, norm=True)
        if "uv1" in m: at["TEXCOORD_1"] = self.put(m["uv1"].astype(np.float32), 34962)
        if "J" in m: at["JOINTS_0"] = self.put(m["J"].astype(np.uint8), 34962); at["WEIGHTS_0"] = self.put(m["W"].astype(np.uint8), 34962, norm=True)
        F = m["F"].astype(np.uint32); F = F.astype(np.uint16) if len(m["V"]) < 65535 else F; return at, self.put(F.ravel(), 34963)
    def save(self, path, bones, parents, joints, meshes, materials, scale=1.0, animations=()):
        nodes = [dict(name="figure", scale=[scale] * 3, children=[])]; first = 1; parents = [int(q) for q in parents]
        for i, b in enumerate(bones):
            p = parents[i]; t = joints[i] - (joints[p] if p >= 0 else 0); nodes.append(dict(name=str(b), translation=[float(q) for q in t]))
        for i, p in enumerate(parents):
            q = nodes[0] if p < 0 else nodes[first + p]; q.setdefault("children", []).append(first + i)
        inv = np.tile(np.eye(4, dtype=np.float32), (len(bones), 1, 1)); inv[:, 3, :3] = -np.asarray(joints); skin = dict(joints=list(range(first, first + len(bones))), skeleton=first, inverseBindMatrices=self.put(inv.reshape(len(bones), 16), kind="MAT4")); ms = []
        for m in meshes:
            ms.append(self.mesh(m)); on = m.get("on")      # rides on one bone, its points measured from there
            nodes.append(dict(name=m["name"], mesh=len(ms) - 1, **({} if on else dict(skin=0)))); (nodes[first + list(map(str, bones)).index(on)] if on else nodes[0]).setdefault("children", []).append(len(nodes) - 1)
        g = dict(asset=dict(version="2.0", generator="opus-settlement art/glb.py"), scene=0, scenes=[dict(nodes=[0])], nodes=nodes, meshes=ms, skins=[skin], materials=materials)
        if animations:
            g["animations"] = []
            for a in animations:
                sm, ch = [], []
                for node, path_, times, vals in a["tracks"]:
                    if isinstance(node, str): node = next(i for i, q in enumerate(nodes) if q.get("name") == node) - first      # a mesh, by name
                    sm.append(dict(input=self.put(times.astype(np.float32), bounds=True), output=self.put(vals.astype(np.float32)), interpolation="LINEAR")); ch.append(dict(sampler=len(sm) - 1, target=dict(node=first + node, path=path_)))
                g["animations"].append(dict(name=a["name"], samplers=sm, channels=ch))
        self.bin += b"\0" * (-len(self.bin) % 4); g.update(accessors=self.acc, bufferViews=self.views, buffers=[dict(byteLength=len(self.bin))]); j = json.dumps(g, separators=(",", ":")).encode(); j += b" " * (-len(j) % 4)
        with open(path, "wb") as f: f.write(struct.pack("<III", 0x46546C67, 2, 28 + len(j) + len(self.bin)) + struct.pack("<II", len(j), 0x4E4F534A) + j + struct.pack("<II", len(self.bin), 0x004E4942) + bytes(self.bin))
def sizes(path, i):
    """Largest side of each picture by kind of asset. The engine holds at most 2 GB of decoded files, pictures at four bytes a pixel, and never gives any
    back; dev/budget.py adds it all up. The full pictures stay on disk, so a bigger budget needs no new bake."""
    from pathlib import Path
    kind, name = Path(path).parent.name, Path(path).stem
    if kind == "things": return dict(base=1024, normal=512, rough=256)
    if kind == "beasts": return dict(base=2048, normal=1024, rough=256) if name in ("horse", "cow") else dict(base=1024, normal=512, rough=256)
    if kind == "folk": return dict(base=2048, normal=1024, rough=256) if i == 0 else dict(base=1536, normal=768, rough=256)
    return {}
def picture(p, most):
    """A picture file as JPEG, no larger than allowed."""
    raw = open(p, "rb").read()
    if not most: return raw
    import io
    from PIL import Image
    im = Image.open(io.BytesIO(raw)); k = most / max(im.size)
    if k >= 1: return raw
    out = io.BytesIO(); im.resize((round(im.width * k), round(im.height * k)), Image.LANCZOS).save(out, "JPEG", quality=93, subsampling=0); return out.getvalue()
def embed(path, looks):
    """Adds pictures to a finished file. looks = {material index: {"base": jpg, "normal": jpg, "rough": jpg}}; the same path may hold several materials. second: the colour is laid out by the second coordinates."""
    raw = open(path, "rb").read(); n = struct.unpack("<I", raw[12:16])[0]; g = json.loads(raw[20:20 + n]); body = bytearray(raw[28 + n:28 + n + struct.unpack("<I", raw[20 + n:24 + n])[0]])
    if g.get("images"):      # replace earlier pictures: they always sit at the end
        first = min(i["bufferView"] for i in g["images"]); body = body[: g["bufferViews"][first]["byteOffset"]]; g["bufferViews"] = g["bufferViews"][:first]
    g["images"], g["textures"], g["samplers"] = [], [], [dict(magFilter=9729, minFilter=9987, wrapS=10497, wrapT=10497)]
    def tex(p, most=None):
        d = picture(p, most); body.extend(b"\0" * (-len(body) % 4)); g["bufferViews"].append(dict(buffer=0, byteOffset=len(body), byteLength=len(d))); body.extend(d); g["images"].append(dict(bufferView=len(g["bufferViews"]) - 1, mimeType="image/png" if d[:4] == b"\x89PNG" else "image/jpeg")); g["textures"].append(dict(sampler=0, source=len(g["images"]) - 1)); return dict(index=len(g["textures"]) - 1)
    for i, k in looks.items():
        m = g["materials"][i]; p = m["pbrMetallicRoughness"]; z = sizes(path, i); p["baseColorTexture"] = {**tex(k["base"], z.get("base")), **({"texCoord": 1} if k.get("second") else {})}
        if "rough" in k: p["metallicRoughnessTexture"] = tex(k["rough"], z.get("rough")); p["roughnessFactor"] = 1.0; p["metallicFactor"] = p.get("metallicFactor", 0.0) if k.get("keep") else 0.0
        if "normal" in k: m["normalTexture"] = {**tex(k["normal"], z.get("normal")), "scale": k.get("strength", 1.0)}
    body.extend(b"\0" * (-len(body) % 4)); g["buffers"] = [dict(byteLength=len(body))]; j = json.dumps(g, separators=(",", ":")).encode(); j += b" " * (-len(j) % 4)
    with open(path, "wb") as f: f.write(struct.pack("<III", 0x46546C67, 2, 28 + len(j) + len(body)) + struct.pack("<II", len(j), 0x4E4F534A) + j + struct.pack("<II", len(body), 0x004E4942) + bytes(body))

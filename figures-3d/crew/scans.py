"""Packs the scanned things of the harbour (Poly Haven, CC0) into one small model file with one shared picture sheet -> crew/play/assets/scans.glb, scans_diff/nor/arm.webp"""
import json, struct
from pathlib import Path
import numpy as np, cv2
here = Path(__file__).resolve().parent; M = here.parent / "third_party/polyhaven_models"; out = here / "play/assets"
W, H = 4096, 2048; CELL = {"lifebuoy": (0, 0, 1024), "plastic_crate_02": (1024, 0, 1024), "Barrel_02": (2048, 0, 1024), "wooden_crate_01": (3072, 0, 1024), "old_tyre": (0, 1024, 1024), "hand_truck": (1024, 1024, 1024), "metal_jerrycan": (2048, 1024, 1024), "ocean_buoy": (3072, 1024, 512), "lateral_sea_marker": (3584, 1024, 512), "utility_box_02": (3072, 1536, 512), "barrel_03": (3584, 1536, 512)}
sheet = {k: np.zeros((H, W, 3), np.uint8) for k in ("diff", "nor", "arm")}; blob = bytearray(); views, acc, meshes, nodes = [], [], [], []
def view(b, target): global blob; blob += b"\0" * (-len(blob) % 4); views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(b), "target": target}); blob += b; return len(views) - 1
def accessor(a, kind, comp, norm=False, target=34962, ends=False):
    d = {"bufferView": view(a.tobytes(), target), "componentType": comp, "count": len(a), "type": kind}
    if norm: d["normalized"] = True
    if ends: d["min"], d["max"] = a.min(0).tolist(), a.max(0).tolist()
    acc.append(d); return len(acc) - 1
KIND = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}; COMP = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
for name, (cx, cy, s) in CELL.items():
    d = M / name; g = json.loads((d / f"{name}.gltf").read_text(encoding="utf-8")); buf = [(d / b["uri"]).read_bytes() for b in g["buffers"]]
    def read(i): a = g["accessors"][i]; v = g["bufferViews"][a["bufferView"]]; t = COMP[a["componentType"]]; n = KIND[a["type"]]; o = v.get("byteOffset", 0) + a.get("byteOffset", 0); assert v.get("byteStride", 0) in (0, np.dtype(t).itemsize * n); return np.frombuffer(buf[v["buffer"]], t, a["count"] * n, o).reshape(-1, n)
    P, N, U, I = [], [], [], []; base = 0
    for n in g["nodes"]:
        if "mesh" not in n: continue
        assert "matrix" not in n; q = n.get("rotation", [0, 0, 0, 1]); x, y, z, w = q; R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]); t = np.array(n.get("translation", [0, 0, 0])); sc = np.array(n.get("scale", [1, 1, 1]))
        for p in g["meshes"][n["mesh"]]["primitives"]: a = p["attributes"]; pos = read(a["POSITION"]) * sc @ R.T + t; nor = read(a["NORMAL"]) @ R.T; uv = read(a["TEXCOORD_0"]); P.append(pos); N.append(nor); U.append(uv); I.append(read(p["indices"]).ravel().astype(np.uint32) + base); base += len(pos)
    P, N, U, I = np.concatenate(P).astype(np.float32), np.concatenate(N), np.concatenate(U), np.concatenate(I); mid = (P[:, [0, 2]].max(0) + P[:, [0, 2]].min(0)) / 2; P[:, 0] -= mid[0]; P[:, 2] -= mid[1]
    for k, f in (("diff", "diff"), ("nor", "nor_gl"), ("arm", "arm")): im = cv2.imread(str(d / "textures" / f"{name}_{f}_1k.jpg")); sheet[k][cy:cy + s, cx:cx + s] = cv2.resize(im, (s, s), interpolation=cv2.INTER_AREA)
    U = np.clip(U, .5 / s, 1 - .5 / s) * s; uv = np.stack([(U[:, 0] + cx) / W, (U[:, 1] + cy) / H], -1); n8 = np.zeros((len(N), 4), np.int8); n8[:, :3] = np.round(N / np.linalg.norm(N, axis=1, keepdims=True) * 127)
    small = len(P) < 65536; at = {"POSITION": accessor(P, "VEC3", 5126, ends=True), "NORMAL": None, "TEXCOORD_0": accessor(np.round(uv * 65535).astype(np.uint16), "VEC2", 5123, True)}
    v = view(n8.tobytes(), 34962); views[v]["byteStride"] = 4; acc.append({"bufferView": v, "componentType": 5120, "count": len(P), "type": "VEC3", "normalized": True}); at["NORMAL"] = len(acc) - 1; meshes.append({"name": name, "primitives": [{"attributes": at, "indices": accessor(I.astype(np.uint16 if small else np.uint32), "SCALAR", 5123 if small else 5125, target=34963)}]}); nodes.append({"name": name, "mesh": len(meshes) - 1}); print(f"{name:20s} {len(I) // 3:6d} triangles  size {np.round(P.max(0) - P.min(0), 2)}  lowest {P[:, 1].min():.3f}")
g = {"asset": {"version": "2.0"}, "extensionsUsed": ["KHR_mesh_quantization"], "extensionsRequired": ["KHR_mesh_quantization"], "scene": 0, "scenes": [{"nodes": list(range(len(nodes)))}], "nodes": nodes, "meshes": meshes, "accessors": acc, "bufferViews": views, "buffers": [{"byteLength": len(blob)}]}
j = json.dumps(g, separators=(",", ":")).encode(); j += b" " * (-len(j) % 4); blob += b"\0" * (-len(blob) % 4); (out / "scans.glb").write_bytes(struct.pack("<III", 0x46546C67, 2, 28 + len(j) + len(blob)) + struct.pack("<II", len(j), 0x4E4F534A) + j + struct.pack("<II", len(blob), 0x004E4942) + bytes(blob))
for k, im in sheet.items():
    if k != "diff": im = cv2.resize(im, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(out / f"scans_{k}.webp"), im, [cv2.IMWRITE_WEBP_QUALITY, {"diff": 84, "nor": 86, "arm": 78}[k]]); print(k, (out / f"scans_{k}.webp").stat().st_size // 1000, "kB")
print("scans.glb", (out / "scans.glb").stat().st_size // 1000, "kB")

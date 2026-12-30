"""Blender preview. blender -b --factory-startup -P art/look.py -- PARTS.npz OUT.png WIDTHxHEIGHT "az,el,dist,tx,ty,tz,fov" ...
PARTS.npz holds NAME_v, NAME_f and optionally NAME_c (per-vertex RGB), NAME_uv (per-corner) + NAME_img (path)."""
import bpy, sys, math
import numpy as np
from mathutils import Vector
a = sys.argv[sys.argv.index("--") + 1:]
import os
d = np.load(a[0], allow_pickle=True); out = os.path.abspath(a[1]); W, H = map(int, a[2].split("x")); views = [tuple(map(float, v.split(","))) for v in a[3:]]
for o in list(bpy.data.objects): bpy.data.objects.remove(o)
sc = bpy.context.scene
yup = lambda v: np.stack([v[:, 0], -v[:, 2], v[:, 1]], 1)
for n in sorted({k[:-2] for k in d.files if k.endswith("_v")}):
    V, F = yup(d[n + "_v"].astype(np.float64)), d[n + "_f"].astype(np.int32)
    me = bpy.data.meshes.new(n); me.from_pydata(V.tolist(), [], F.tolist()); me.update()
    me.shade_smooth()
    mat = bpy.data.materials.new(n); mat.use_nodes = True; nt = mat.node_tree; b = nt.nodes["Principled BSDF"]; b.inputs["Roughness"].default_value = float(d[n + "_r"]) if n + "_r" in d.files else 0.7
    link = None
    if n + "_c" in d.files:
        at = me.color_attributes.new("Col", "FLOAT_COLOR", "POINT"); c = d[n + "_c"]; at.data.foreach_set("color", np.concatenate([c, np.ones((len(c), 1))], 1).astype(np.float32).ravel())
        vc = nt.nodes.new("ShaderNodeVertexColor"); vc.layer_name = "Col"; link = vc.outputs["Color"]
    if n + "_uv" in d.files:
        l = me.uv_layers.new(name="UV"); l.data.foreach_set("uv", d[n + "_uv"].astype(np.float32).reshape(-1))
        t = nt.nodes.new("ShaderNodeTexImage"); t.image = bpy.data.images.load(str(d[n + "_img"])); tl = t.outputs["Color"]
        if link is not None:
            m = nt.nodes.new("ShaderNodeMix"); m.data_type = "RGBA"; m.blend_type = "MULTIPLY"; m.inputs["Factor"].default_value = 1; nt.links.new(tl, m.inputs[6]); nt.links.new(link, m.inputs[7]); link = m.outputs[2]
        else: link = tl
        if n + "_nrm" in d.files:
            ti = nt.nodes.new("ShaderNodeTexImage"); ti.image = bpy.data.images.load(str(d[n + "_nrm"])); ti.image.colorspace_settings.name = "Non-Color"; nm = nt.nodes.new("ShaderNodeNormalMap"); nt.links.new(ti.outputs["Color"], nm.inputs["Color"]); nt.links.new(nm.outputs["Normal"], b.inputs["Normal"])
    if link is not None: nt.links.new(link, b.inputs["Base Color"])
    me.materials.append(mat); o = bpy.data.objects.new(n, me); sc.collection.objects.link(o)
w = bpy.data.worlds.new("w"); sc.world = w; w.use_nodes = True; w.node_tree.nodes["Background"].inputs[0].default_value = (0.42, 0.5, 0.62, 1); w.node_tree.nodes["Background"].inputs[1].default_value = 0.75
def sun(e, rx, rz, col, ang=2.0):
    l = bpy.data.lights.new("s", "SUN"); l.energy = e; l.angle = math.radians(ang); l.color = col; o = bpy.data.objects.new("s", l); o.rotation_euler = (math.radians(rx), 0, math.radians(rz)); sc.collection.objects.link(o)
sun(3.6, 48, 42, (1, 0.93, 0.82)); sun(0.7, 60, -120, (0.7, 0.8, 1))
sc.render.engine = "BLENDER_EEVEE"; sc.eevee.taa_render_samples = 24
sc.view_settings.view_transform = "AgX"; sc.view_settings.look = "AgX - Medium High Contrast"
cam = bpy.data.cameras.new("c"); co = bpy.data.objects.new("c", cam); sc.collection.objects.link(co); sc.camera = co; cam.clip_start = 0.01
sc.render.resolution_x, sc.render.resolution_y = W, H; tiles = []
for i, (az, el, dist, tx, ty, tz, fov) in enumerate(views):
    t = Vector((tx, -tz, ty)); a1, e1 = math.radians(az), math.radians(el)
    co.location = t + Vector((math.sin(a1) * math.cos(e1), -math.cos(a1) * math.cos(e1), math.sin(e1))) * dist; co.rotation_euler = (t - co.location).to_track_quat("-Z", "Y").to_euler(); cam.angle = math.radians(fov)
    sc.render.filepath = f"{out[:-4]}_{i}.png"; bpy.ops.render.render(write_still=True); tiles.append(sc.render.filepath)
import subprocess
ims = [bpy.data.images.load(t) for t in tiles]; A = [np.array(im.pixels[:]).reshape(H, W, 4) for im in ims]
S = np.concatenate(A, 1); im = bpy.data.images.new("sheet", S.shape[1], H); im.pixels = S.ravel().tolist() if S.size < 1 else S.ravel(); im.filepath_raw = out; im.file_format = "PNG"; im.save()
import os
for t in tiles: os.remove(t)
print("saved", out, S.shape)

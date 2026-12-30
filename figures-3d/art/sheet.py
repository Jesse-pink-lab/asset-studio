"""Orthographic studio renders of a parts file, for repainting. blender -b --factory-startup -P art/sheet.py -- PARTS.npz OUTDIR SPAN VIEW ...
Each VIEW is name:azimuth[:cx,cy[:span]]; azimuth 0 = front, 90 = the figure's left side. Images are 1024x1536; SPAN is the height covered in metres."""
import bpy, sys, os, math
import numpy as np
from mathutils import Vector
a = sys.argv[sys.argv.index("--") + 1:]; d = np.load(a[0], allow_pickle=True); out = os.path.abspath(a[1]); span = float(a[2]); os.makedirs(out, exist_ok=True)
W, H = (int(v) for v in os.environ.get("SHEET", "1024x1536").split("x"))
for o in list(bpy.data.objects): bpy.data.objects.remove(o)
sc = bpy.context.scene; yup = lambda v: np.stack([v[:, 0], -v[:, 2], v[:, 1]], 1)
for n in sorted({k[:-2] for k in d.files if k.endswith("_v")}):
    me = bpy.data.meshes.new(n); me.from_pydata(yup(d[n + "_v"].astype(np.float64)).tolist(), [], d[n + "_f"].tolist()); me.update(); me.shade_smooth()
    m = bpy.data.materials.new(n); m.use_nodes = True; nt = m.node_tree; b = nt.nodes["Principled BSDF"]; b.inputs["Roughness"].default_value = 0.85; b.inputs["Specular IOR Level"].default_value = 0.2; link = None
    if n + "_c" in d.files:
        at = me.color_attributes.new("Col", "FLOAT_COLOR", "POINT"); c = d[n + "_c"]; at.data.foreach_set("color", np.concatenate([c, np.ones((len(c), 1))], 1).astype(np.float32).ravel()); vc = nt.nodes.new("ShaderNodeVertexColor"); vc.layer_name = "Col"; link = vc.outputs["Color"]
    if n + "_uv" in d.files:
        l = me.uv_layers.new(name="UV"); l.data.foreach_set("uv", d[n + "_uv"].astype(np.float32).reshape(-1)); t = nt.nodes.new("ShaderNodeTexImage"); t.image = bpy.data.images.load(str(d[n + "_img"])); link = t.outputs["Color"]
    if link: nt.links.new(link, b.inputs["Base Color"])
    me.materials.append(m); sc.collection.objects.link(bpy.data.objects.new(n, me))
w = bpy.data.worlds.new("w"); sc.world = w; w.use_nodes = True; bg = w.node_tree.nodes["Background"]; bg.inputs[0].default_value = (0.75, 0.75, 0.75, 1); bg.inputs[1].default_value = 0.9
cam = bpy.data.cameras.new("c"); co = bpy.data.objects.new("c", cam); sc.collection.objects.link(co); sc.camera = co; cam.type = "ORTHO"; cam.clip_start = 0.01; cam.clip_end = 50
key = bpy.data.lights.new("k", "AREA"); key.energy = 160; key.size = 3.5; ko = bpy.data.objects.new("k", key); sc.collection.objects.link(ko)
sc.render.engine = "BLENDER_EEVEE"; sc.eevee.taa_render_samples = 32; sc.view_settings.view_transform = "Standard"; sc.render.resolution_x, sc.render.resolution_y = W, H; sc.render.film_transparent = True
for v in a[3:]:
    q = v.split(":"); az = math.radians(float(q[1])); cx, cy = map(float, q[2].split(",")) if len(q) > 2 and q[2] else (0, span / 2 - 0.06); sp = float(q[3]) if len(q) > 3 else span
    dirv = Vector((math.sin(az), -math.cos(az), 0)); right = Vector((math.cos(az), math.sin(az), 0)); t = right * cx + Vector((0, 0, cy))
    co.location = t + dirv * 6; co.rotation_euler = (t - co.location).to_track_quat("-Z", "Y").to_euler(); cam.ortho_scale = sp * max(W, H) / H
    ko.location = t + dirv * 4 + Vector((0, 0, 2.2)) - right * 1.4; ko.rotation_euler = (t - ko.location).to_track_quat("-Z", "Y").to_euler()
    sc.render.filepath = f"{out}/{q[0]}.png"; bpy.ops.render.render(write_still=True)
print("SHEETS", out)

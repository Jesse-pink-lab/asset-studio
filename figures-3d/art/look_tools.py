"""Blender preview of hand tools: blender -b --factory-startup -P art/look_tools.py -- OUT.png WxH "tool,az,el,dist,ty,fov" ..."""
import bpy, sys, os, math
import numpy as np
from mathutils import Vector
a = sys.argv[sys.argv.index("--") + 1:]; out = os.path.abspath(a[0]); W, H = map(int, a[1].split("x")); proj = os.getcwd()
for o in list(bpy.data.objects): bpy.data.objects.remove(o)
bpy.ops.import_scene.gltf(filepath=f"{proj}/assets/models/hand.glb"); sc = bpy.context.scene
for m in bpy.data.materials:
    if not m.use_nodes: continue
    nt = m.node_tree; b = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if b is None: continue
    vc = nt.nodes.new("ShaderNodeVertexColor"); nt.links.new(vc.outputs["Color"], b.inputs["Base Color"]); b.inputs["Metallic"].default_value = 0.0; b.inputs["Roughness"].default_value = 0.6
w = bpy.data.worlds.new("w"); sc.world = w; w.use_nodes = True; bg = w.node_tree.nodes["Background"]; bg.inputs[0].default_value = (0.42, 0.5, 0.62, 1); bg.inputs[1].default_value = 0.8
def sun(e, rx, rz, col): l = bpy.data.lights.new("s", "SUN"); l.energy = e; l.color = col; o = bpy.data.objects.new("s", l); o.rotation_euler = (math.radians(rx), 0, math.radians(rz)); sc.collection.objects.link(o)
sun(3.6, 48, 42, (1, 0.93, 0.82)); sun(0.7, 60, -120, (0.7, 0.8, 1)); sc.render.engine = "BLENDER_EEVEE"; sc.view_settings.view_transform = "AgX"
cam = bpy.data.cameras.new("c"); co = bpy.data.objects.new("c", cam); sc.collection.objects.link(co); sc.camera = co; cam.clip_start = 0.01; sc.render.resolution_x, sc.render.resolution_y = W, H; A = []
def within(o, n):
    while o:
        if o.name.split(".")[0] == n: return True
        o = o.parent
    return False
for i, v in enumerate(a[2:]):
    q = v.split(","); name = q[0]; az, el, dist, ty, fov = map(float, q[1:6])
    for o in bpy.data.objects:
        if o.type == "MESH": o.hide_render = not within(o, name)
    t = Vector((0, 0, ty)); a1, e1 = math.radians(az), math.radians(el); co.location = t + Vector((math.sin(a1) * math.cos(e1), -math.cos(a1) * math.cos(e1), math.sin(e1))) * dist; co.rotation_euler = (t - co.location).to_track_quat("-Z", "Y").to_euler(); cam.angle = math.radians(fov)
    f = f"{out[:-4]}_{i}.png"; sc.render.filepath = f; bpy.ops.render.render(write_still=True); im = bpy.data.images.load(f); A.append(np.array(im.pixels[:]).reshape(H, W, 4)); os.remove(f)
S = np.concatenate(A, 1); im = bpy.data.images.new("sheet", S.shape[1], H); im.pixels = S.ravel(); im.filepath_raw = out; im.file_format = "PNG"; im.save(); print("saved", out)

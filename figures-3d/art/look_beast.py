"""Blender preview of a finished animal: -- NAME OUT.png WxH "az,el,dist,tx,ty,tz,fov[,clip,seconds]" ..."""
import bpy, sys, os, math
import numpy as np
from mathutils import Vector
a = sys.argv[sys.argv.index("--") + 1:]; name, out = a[0], os.path.abspath(a[1]); W, H = map(int, a[2].split("x"))
for o in list(bpy.data.objects): bpy.data.objects.remove(o)
bpy.ops.import_scene.gltf(filepath=f"{os.getcwd()}/assets/models/beasts/{name}.glb"); sc = bpy.context.scene
for m in bpy.data.materials:
    if m.node_tree and "coat" in m.name:
        nt = m.node_tree; b = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"); l = b.inputs["Base Color"].links
        if l: src = l[0].from_socket; vc = nt.nodes.new("ShaderNodeVertexColor"); mx = nt.nodes.new("ShaderNodeMix"); mx.data_type = "RGBA"; mx.blend_type = "MULTIPLY"; mx.inputs["Factor"].default_value = 1; nt.links.new(src, mx.inputs[6]); nt.links.new(vc.outputs["Color"], mx.inputs[7]); nt.links.new(mx.outputs[2], b.inputs["Base Color"])
w = bpy.data.worlds.new("w"); sc.world = w; w.use_nodes = True; bg = w.node_tree.nodes["Background"]; bg.inputs[0].default_value = (0.42, 0.5, 0.62, 1); bg.inputs[1].default_value = 0.8
def sun(e, rx, rz, col): l = bpy.data.lights.new("s", "SUN"); l.energy = e; l.angle = 0.03; l.color = col; o = bpy.data.objects.new("s", l); o.rotation_euler = (math.radians(rx), 0, math.radians(rz)); sc.collection.objects.link(o)
sun(3.6, 48, 42, (1, 0.93, 0.82)); sun(0.7, 60, -120, (0.7, 0.8, 1)); sc.render.engine = "BLENDER_EEVEE"; sc.eevee.taa_render_samples = 24; sc.view_settings.view_transform = "AgX"; sc.view_settings.look = "AgX - Medium High Contrast"; sc.render.fps = 24
cam = bpy.data.cameras.new("c"); co = bpy.data.objects.new("c", cam); sc.collection.objects.link(co); sc.camera = co; cam.clip_start = 0.01; sc.render.resolution_x, sc.render.resolution_y = W, H; A = []; arm = next((o for o in bpy.data.objects if o.type == "ARMATURE"), None)
for i, v in enumerate(a[3:]):
    q = v.split(","); az, el, dist, tx, ty, tz, fov = map(float, q[:7])
    if arm:
        ad = arm.animation_data or arm.animation_data_create()
        for t in list(ad.nla_tracks): t.mute = True
        if len(q) > 7: act = next(x for x in bpy.data.actions if x.name.split("_")[0] == q[7] or x.name.startswith(q[7])); ad.action = act; ad.action_slot = act.slots[0] if hasattr(act, "slots") and len(act.slots) else None; sc.frame_set(int(float(q[8]) * 24) + 1)
        else: ad.action = None; [setattr(b, "rotation_quaternion", (1, 0, 0, 0)) or setattr(b, "location", (0, 0, 0)) for b in arm.pose.bones]
    t = Vector((tx, -tz, ty)); a1, e1 = math.radians(az), math.radians(el); co.location = t + Vector((math.sin(a1) * math.cos(e1), -math.cos(a1) * math.cos(e1), math.sin(e1))) * dist; co.rotation_euler = (t - co.location).to_track_quat("-Z", "Y").to_euler(); cam.angle = math.radians(fov); f = f"{out[:-4]}_{i}.png"; sc.render.filepath = f; bpy.ops.render.render(write_still=True); im = bpy.data.images.load(f); A.append(np.array(im.pixels[:]).reshape(H, W, 4)); os.remove(f)
S = np.concatenate(A, 1); im = bpy.data.images.new("sheet", S.shape[1], H); im.pixels = S.ravel(); im.filepath_raw = out; im.file_format = "PNG"; im.save(); print("saved", out)

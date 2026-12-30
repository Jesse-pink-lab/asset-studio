"""Drapes a villager's garments. blender -b --factory-startup -P art/drape.py -- NAME [frames]
Reads art/build/NAME_body.npz and NAME_base.npz, writes NAME_cloth.npz with the settled points of every garment."""
import bpy, sys, os, time
import numpy as np
a = sys.argv[sys.argv.index("--") + 1:]; name = a[0]; frames = int(a[1]) if len(a) > 1 else 60
root = os.path.dirname(os.path.abspath(bpy.context.space_data.text.filepath if bpy.context.space_data else __file__)); t0 = time.time()
b = np.load(f"{root}/build/{name}_body.npz"); base = np.load(f"{root}/build/{name}_base.npz")
for o in list(bpy.data.objects): bpy.data.objects.remove(o)
sc = bpy.context.scene; sc.frame_start, sc.frame_end = 1, frames; sc.render.fps = 24
yup = lambda v: np.stack([v[:, 0], -v[:, 2], v[:, 1]], 1).astype(np.float64); back = lambda v: np.stack([v[:, 0], v[:, 2], -v[:, 1]], 1)
def mesh(n, V, F):
    me = bpy.data.meshes.new(n); me.from_pydata(yup(V).tolist(), [], F.tolist()); me.update(); o = bpy.data.objects.new(n, me); sc.collection.objects.link(o); return o
def solid(n, V, F, ratio, gap=0.004, friction=12):
    o = mesh(n, V, F); d = o.modifiers.new("d", "DECIMATE"); d.ratio = ratio
    dg = bpy.context.evaluated_depsgraph_get(); me = bpy.data.meshes.new_from_object(o.evaluated_get(dg)); o.modifiers.clear(); o.data = me
    o.modifiers.new("c", "COLLISION"); c = o.collision; c.thickness_outer = gap; c.thickness_inner = 0.05; c.cloth_friction = friction; c.damping = 0.5; return o
solid("body", b["V"], b["tri"][np.abs(b["w"][b["tri"]][:, :, 4]).max(1) < 0.9], 0.22)
def cloth(n, V, Q, pin, goal, stiff, bend, mass, gap=0.004, tighten=22):
    o = mesh(n, V, Q); o.shape_key_add(name="Basis"); k = o.shape_key_add(name="goal"); k.data.foreach_set("co", yup(goal).astype(np.float32).ravel())
    k.value = 0; k.keyframe_insert("value", frame=1); k.value = 1; k.keyframe_insert("value", frame=tighten)
    vg = o.vertex_groups.new(name="pin")
    for v in np.nonzero(pin > 0)[0]: vg.add([int(v)], float(pin[v]), "REPLACE")
    m = o.modifiers.new("cloth", "CLOTH"); s = m.settings; s.quality = 9; s.mass = mass; s.air_damping = 1.5
    s.tension_stiffness = s.compression_stiffness = stiff; s.shear_stiffness = stiff * 0.45; s.bending_stiffness = bend; s.tension_damping = s.compression_damping = 5; s.shear_damping = 5; s.bending_damping = 0.6
    s.vertex_group_mass = "pin"; s.pin_stiffness = 1; c = m.collision_settings; c.use_collision = True; c.distance_min = gap; c.use_self_collision = True; c.self_distance_min = 0.004; c.collision_quality = 3; c.self_friction = 6
    m.point_cache.frame_start, m.point_cache.frame_end = 1, frames; return o
out = {}
g = cloth("main", base["main_V"], base["main_Q"], base["main_pin"], base["main_goal"], 14, 0.35, 0.28)
for f in range(1, frames + 1): sc.frame_set(f)
def settled(o):
    e = o.evaluated_get(bpy.context.evaluated_depsgraph_get()); n = len(e.data.vertices); c = np.zeros(n * 3, np.float32); e.data.vertices.foreach_get("co", c); return back(c.reshape(-1, 3))
out["main"] = settled(g)
np.savez_compressed(f"{root}/build/{name}_cloth.npz", **out)
print(f"DRAPED {name} in {time.time() - t0:.0f}s, moved {np.linalg.norm(out['main'] - base['main_V'], axis=1).mean() * 100:.1f} cm on average, lowest {out['main'][:, 1].min():.3f}", flush=True)

"""The rescuer as a Blender scene: every garment an object of its own, 65 bones, all movements as actions, light, floor and a camera that follows him.

blender -b --factory-startup -P crew/blend.py -- rescuer.glb rescuer.blend [pictures]      made and tested with Blender 5.2
rescuer.glb is the one with movements (crew/play/tools/moves.mjs). Pictures: a folder; four pictures are drawn there to look at.
Blender writes the path a file is saved under into the file. Save under a neutral one (Windows: subst R: FOLDER) before you give it away.
"""
import bpy, math, sys; from pathlib import Path; from mathutils import Vector
IN, OUT, *more = [a for a in sys.argv[sys.argv.index("--") + 1:]]
GROUPS = {"Clothes": "hood sleeveL sleeveR waist vest pack trousers bootL bootR", "Webbing and metal": "webbing reflective thread brass radio cords badge", "Head and hands": "skin teeth eyes hair fuzz hands under"}
NOTE = """THE RESCUER

Press Space: he walks. The skeleton is the object "figure".
Another movement: select "figure", open the Dope Sheet, choose Action Editor, pick one from the list.
  play_*   standing, walking, running, greeting, speaking into the radio, as in the browser page
  rec_*    the recordings the page searches ten times a second, as they are (hands may brush the vest)
30 pictures a second. The movements carry him through the scene: the hips hold the way he goes.

The face: 16 shape keys on "skin", "teeth" and "hair" (blink, smileL, smileR, jaw ...). Move all three together.
Each garment is an object of its own. Under the clothes there is no body, only head, hands and forearms.
There is no older Blender file than this one: he was made by scripts (crew/README.md). This scene is made from the finished model by crew/blend.py.

WHOM TO NAME WHEN YOU PUBLISH
Movement: HOLD, RAI Institute and Boston Dynamics, CC BY 4.0, adapted. Greeting: Microsoft Rocketbox library, MIT.
Head and body: GNM, Google, Apache License 2.0, changed. The rest: own work, all rights reserved; ask before you pass it on.
"""
bpy.ops.wm.read_factory_settings(use_empty=True); S = bpy.context.scene; S.name = "Rescuer"; S.render.fps = 30; S.render.fps_base = 1
bpy.ops.import_scene.gltf(filepath=IN, bone_heuristic="TEMPERANCE", import_pack_images=True)
A = next(o for o in bpy.data.objects if o.type == "ARMATURE"); A.name = A.data.name = "figure"; A.show_in_front = True; A.data.display_type = "STICK"; meshes = {o.name: o for o in bpy.data.objects if o.type == "MESH" and any(m.type == "ARMATURE" for m in o.modifiers)}
root = S.collection; homes = list(bpy.data.collections)
def into(name, objs):
    c = bpy.data.collections.new(name); root.children.link(c)
    for o in objs: [u.objects.unlink(o) for u in list(o.users_collection)]; c.objects.link(o)
for g, names in GROUPS.items(): into(g, [meshes.pop(n) for n in names.split()])
assert not meshes, list(meshes); into("Skeleton", [A])
for o in [o for o in bpy.data.objects if o.type == "MESH" and not any(m.type == "ARMATURE" for m in o.modifiers)]: bpy.data.objects.remove(o)      # the shape the importer gives to bones
for c in homes:
    if not c.objects and not c.children: bpy.data.collections.remove(c)
for i in bpy.data.images: i.filepath = i.filepath_raw = ""      # they are packed
# movements
acts = sorted(bpy.data.actions, key=lambda a: a.name); ad = A.animation_data
for t in list(ad.nla_tracks): ad.nla_tracks.remove(t)
for a in acts: a.use_fake_user = True
def show(name):
    a = bpy.data.actions[name]; ad.action = a
    if a.slots: ad.action_slot = a.slots[0]
    S.frame_start, S.frame_end = 0, int(round(a.frame_range[1])); S.frame_set(0); return a
# floor, light, camera
def mat(name, c, rough): m = bpy.data.materials.new(name); m.use_nodes = True; b = m.node_tree.nodes["Principled BSDF"]; b.inputs["Base Color"].default_value = (*c, 1); b.inputs["Roughness"].default_value = rough; return m
me = bpy.data.meshes.new("floor"); me.from_pydata([(-400, -400, 0), (400, -400, 0), (400, 400, 0), (-400, 400, 0)], [], [(0, 1, 2, 3)]); me.materials.append(mat("floor", (.23, .24, .25), .9)); floor = bpy.data.objects.new("floor", me); root.objects.link(floor)
sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN")); sun.data.energy = 3.2; sun.data.angle = math.radians(2); sun.data.color = (1, .90, .78); sun.rotation_euler = (math.radians(52), 0, math.radians(38)); root.objects.link(sun)
W = bpy.data.worlds.new("sky"); S.world = W; W.use_nodes = True; bg = W.node_tree.nodes.get("Background") or W.node_tree.nodes.new("ShaderNodeBackground"); bg.inputs[0].default_value = (.52, .62, .74, 1); bg.inputs[1].default_value = .75
aim = bpy.data.objects.new("aim", None); aim.empty_display_size = .1; root.objects.link(aim); k = aim.constraints.new("COPY_LOCATION"); k.target, k.subtarget = A, "hips"; k.use_z = False; aim.location = (0, 0, .92)
cam = bpy.data.objects.new("camera", bpy.data.cameras.new("camera")); cam.data.lens = 50; cam.parent = aim; cam.location = (2.1, -6.0, .55); root.objects.link(cam); t = cam.constraints.new("TRACK_TO"); t.target = aim; t.track_axis, t.up_axis = "TRACK_NEGATIVE_Z", "UP_Y"; S.camera = cam
S.render.resolution_x, S.render.resolution_y = 1280, 720; S.render.filepath = "//pictures/"; S.view_settings.view_transform = "AgX"
bpy.data.texts.new("READ ME").write(NOTE); show("play_walk"); bpy.data.orphans_purge(do_recursive=True)
print("SAY", len(A.data.bones), "bones,", len([o for o in bpy.data.objects if o.type == "MESH"]) - 1, "garments and parts,", len(bpy.data.actions), "actions,", {o.name: len(o.data.shape_keys.key_blocks) - 1 for o in bpy.data.objects if o.type == "MESH" and o.data.shape_keys})
if more:
    engines = [e.identifier for e in type(S.render).bl_rna.properties["engine"].enum_items]; S.render.engine = next((e for e in ("BLENDER_EEVEE", "BLENDER_EEVEE_NEXT", "CYCLES") if e in engines), engines[0]); S.render.image_settings.file_format = "JPEG"
    for name, f in (("play_walk", 70), ("play_run", 60), ("play_greet", 50), ("rec_walk_jog_001", 900)): show(name); S.frame_set(f); S.render.filepath = str(Path(more[0]) / f"{name}.jpg"); bpy.ops.render.render(write_still=True)
    show("play_walk"); S.render.filepath = "//pictures/"
for s in bpy.data.screens:      # file windows remember a folder of this computer
    for area in s.areas:
        for space in area.spaces:
            if space.type == "FILE_BROWSER" and space.params: space.params.directory = b"/" * 1000; space.params.directory = b"//"; print("SAY file window emptied")      # first the whole field, then short: the rest would stay behind it
bpy.ops.wm.save_as_mainfile(filepath=OUT, compress=True, check_existing=False); print("SAY saved", round(Path(OUT).stat().st_size / 1e6, 1), "MB")

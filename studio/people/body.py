import bpy,sys,os,importlib,addon_utils,time
from pathlib import Path
from math import *
from mathutils import Vector,Matrix
# Makes the naked body of one person from a recipe. Called by studio/make.py.
ROOT=Path(__file__).resolve().parents[2];PK=ROOT/'assets'/'characters'/'pack';T0=time.time()
mod=addon_utils.enable('bl_ext.user_default.mpfb',default_set=True);print('SAY addon',bool(mod))
HS=importlib.import_module('bl_ext.user_default.mpfb.services.humanservice').HumanService
TS=importlib.import_module('bl_ext.user_default.mpfb.services.targetservice').TargetService
for o in list(bpy.data.objects):bpy.data.objects.remove(o)
import json;work=Path(sys.argv[sys.argv.index('--')+1]);RC=json.loads((work/'recipe.json').read_text(encoding='utf8'));w=RC['body']
m=TS.get_default_macro_info_dict()
for k in('gender','age','muscle','weight','height','proportions'):m[k]=w.get(k,.5)
m['race']=w.get('race',{'asian':0.05,'caucasian':.8,'african':.15})
b=HS.create_human(macro_detail_dict=m,scale=.1,mask_helpers=True,detailed_helpers=True)
# the bones of the face, person by person: {"nose/nose-hump-incr":.8, "cheek/cheek-volume-incr":.5 (both sides)}
import gzip
TD=ROOT/'vendor'/'bl'/'extensions'/'user_default'/'mpfb'/'data'/'targets'
for k,v in w.get('face',{}).items():
    d,n=k.split('/')
    for f in([TD/d/f'{n}.target.gz'] if (TD/d/f'{n}.target.gz').exists() else [TD/d/f'{s_}-{n}.target.gz' for s_ in 'lr']):
        if not f.exists():raise SystemExit(f'FAIL no face shape {f}')
        TS.load_target(b,str(f),weight=v,name=f.name[:-10])
rig=HS.add_builtin_rig(b,'cmu_mb')
HS.set_character_skin(str(PK/'skins'/w['skin']),b,skin_type='GAMEENGINE',material_instances=False)
for t,p in(('Hair','hair/'+w['hair']),('Eyes','eyes/low-poly/low-poly.mhclo'),('Eyebrows','eyebrows/eyebrow001/eyebrow001.mhclo')):
    try:HS.add_mhclo_asset(str(PK/p),b,asset_type=t,subdiv_levels=0,material_type='GAMEENGINE')
    except Exception as e:print('FAIL',p,repr(e)[:200])
bpy.context.view_layer.update()
for o in bpy.data.objects:print('SAY',o.name,o.type,len(o.data.vertices) if o.type=='MESH' else len(o.data.bones) if o.type=='ARMATURE' else '',tuple(round(x,2) for x in o.dimensions),[x.type for x in o.modifiers])
print('SAY bones',[x.name for x in rig.data.bones]);print('SAY groups',[g.name for g in b.vertex_groups if not g.name.startswith('joint')][:70])
bpy.ops.wm.save_as_mainfile(filepath=str(work/'body.blend'))
print('SAY body',round(time.time()-T0,1))

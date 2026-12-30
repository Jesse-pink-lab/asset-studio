# Flat front and back views of one dressed person standing still: what the painter paints over. Called by studio/paint.py.
import bpy,sys,json
import numpy as np
from math import *
from pathlib import Path
A=sys.argv[sys.argv.index('--')+1:];work=Path(A[0]);clip=A[1]
bpy.ops.wm.read_factory_settings(use_empty=True);s=bpy.context.scene
with bpy.data.libraries.load(str(work/(clip+'.blend'))) as (src,dst):dst.objects=[o for o in src.objects if o.startswith(('F00.','R00.'))]
hold=('Hat','Beard','Sack','Belt','Sole','Beltend','Ribbon','Scabbard','Feather','Pouch','Basket','Sphere','Cylinder','Cube','Cone','Torus','Bow','String','Blade','Axe','Shield','Joint');lo=[9]*3;hi=[-9]*3
for o in dst.objects:
 me=o.data;at=me.attributes.get('rest')
 if at is None or 'eyebrow' in o.name or any(k in o.name for k in hold):print('SAY left out',o.name);continue
 co=np.empty(len(me.vertices)*3,'f4');at.data.foreach_get('vector',co);me.vertices.foreach_set('co',co);me.update();s.collection.objects.link(o);o.hide_render=False;c=co.reshape(-1,3);lo=np.minimum(lo,c.min(0));hi=np.maximum(hi,c.max(0))
TILT=radians(25);up_=lambda c,sg:sg*c[:,1]*sin(TILT)+c[:,2]*cos(TILT)          # seen a little from above, so that shoulders and hair are painted too
V=[up_(np.array([v.co for v in o.data.vertices]),sg) for o in s.objects for sg in(1,-1)];vlo,vhi=min(v.min() for v in V),max(v.max() for v in V)
size=float(max(vhi-vlo,hi[0]-lo[0]))*1.05;mid=[float((lo[0]+hi[0])/2),float((vlo+vhi)/2)]
json.dump({'size':size,'x':mid[0],'v':mid[1],'tilt':TILT},open(work/'paint'/'frame.json','w'))
# clothes are double sheets lying on each other here: make them single. The body under the clothes is cut out, always.
import bmesh
B=json.loads((work/'wear.json').read_text())
for o in s.objects:
 bm=bmesh.new();bm.from_mesh(o.data)
 if o.name.startswith('F00.Skin') and {'veil','hood'}&set(json.loads((work/'recipe.json').read_text(encoding='utf8'))['wear']):
  top=max(v.co.z for v in bm.verts);hd=[v.co.y for v in bm.verts if v.co.z>top-.12];mid_=(min(hd)+max(hd))/2;bmesh.ops.delete(bm,geom=[v for v in bm.verts if v.co.z>top-.004 or (v.co.z>top-.20 and v.co.y>mid_+.030)],context='VERTS')
 if o.name.startswith('F00.Skin'):bmesh.ops.delete(bm,geom=[v for v in bm.verts if B['hem']+.02<v.co.z<B['neck'] and abs(v.co.x)<B['sleeve_x']],context='VERTS')
 bmesh.ops.remove_doubles(bm,verts=bm.verts,dist=.0004);bmesh.ops.recalc_face_normals(bm,faces=bm.faces)
 for f in bm.faces:f.smooth=True
 bm.to_mesh(o.data);bm.free()
s.render.engine='CYCLES';s.cycles.samples=48;s.cycles.use_denoising=True;p=bpy.context.preferences.addons['cycles'].preferences
for kind in('OPTIX','CUDA','HIP','METAL','ONEAPI'):
 try:p.compute_device_type=kind;p.refresh_devices()
 except TypeError:continue
 if any(d.type==kind for d in p.devices):break
else:kind=''
for d in p.devices:d.use=d.type==kind
s.cycles.device='GPU' if kind else 'CPU';s.view_settings.view_transform='Standard';s.world=bpy.data.worlds.new('w');s.world.use_nodes=True;s.world.node_tree.nodes['Background'].inputs[0].default_value=(1,1,1,1);s.world.node_tree.nodes['Background'].inputs[1].default_value=.75
bpy.ops.object.camera_add();c=bpy.context.object;c.data.type='ORTHO';c.data.ortho_scale=size;s.camera=c;s.render.resolution_x=s.render.resolution_y=1024;s.render.film_transparent=True
for n,y,r in(('front',-1,0),('back',1,pi)):
 c.location=(mid[0],y*10*cos(TILT)-y*mid[1]*sin(TILT),mid[1]*cos(TILT)+10*sin(TILT));c.rotation_euler=(pi/2-TILT,0,r);s.render.filepath=str(work/'paint'/f'{n}.png');bpy.ops.render.render(write_still=True)
# the head by itself, large, from four sides
hx,hy,ht,hw=B['head'];HS=.37*hw;HZ=ht-.135*hw;json.dump({'x':hx,'y':hy,'z':HZ,'size':HS,'low':ht-.30*hw},open(work/'paint'/'head.json','w'))
SIDES=(('front',0),('left',pi/2),('back',pi),('right',-pi/2))
def aim_head(r):c.data.ortho_scale=HS;c.location=(hx+sin(r)*5,hy-cos(r)*5,HZ);c.rotation_euler=(pi/2,0,r)
s.render.resolution_x=s.render.resolution_y=768
for n,r in SIDES:aim_head(r);s.render.filepath=str(work/'paint'/f'head-{n}.png');bpy.ops.render.render(write_still=True)
s.render.resolution_x=s.render.resolution_y=1024;c.data.ortho_scale=size
kind=lambda n:n[4:].split('.')[0] if not n[4:].startswith(('Human','Strands','Scalp')) else 'Hair'
kinds=sorted({kind(o.name) for o in s.objects if o.type=='MESH'}-{'Belt','Beard','Fur','Sole'});s.cycles.samples=4;s.cycles.use_denoising=False
for o in s.objects:
 if 'low-poly' in o.name:o['eye']=1
for k in kinds:
 for o in s.objects:
  if o.type=='MESH':o.is_holdout=kind(o.name)!=k and not(k=='Skin' and o.get('eye'))
 for n,y,r in(('front',-1,0),('back',1,pi)):
  c.location=(mid[0],y*10*cos(TILT)-y*mid[1]*sin(TILT),mid[1]*cos(TILT)+10*sin(TILT));c.rotation_euler=(pi/2-TILT,0,r);s.render.filepath=str(work/'paint'/f'mask-{n}-{k}.png');bpy.ops.render.render(write_still=True)
s.render.resolution_x=s.render.resolution_y=768
for o in s.objects:
 if o.type=='MESH':o.is_holdout=kind(o.name) not in('Skin','Hair','Strands')
for n,r in SIDES:aim_head(r);s.render.filepath=str(work/'paint'/f'headmask-{n}.png');bpy.ops.render.render(write_still=True)
print('SAY views',size,mid,kinds)

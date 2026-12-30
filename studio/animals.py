"""Draws a rigged animal for a game's camera, in the same format as the people.
  blender -b --factory-startup -P studio/animals.py -- ox
Sources in assets/animals (vinish.dev, CC BY 4.0: credit them, say that coat, size and pictures were changed)."""
import bpy,sys,json,numpy as np
from math import *
from pathlib import Path
from mathutils import Vector,Matrix
ROOT=Path(__file__).resolve().parents[1];G=json.loads((ROOT/'studio/games/village.json').read_text());P,SC,EL,TURN=G['px'],G['scale'],G['elevation'],G['turn'];GY,GZ=sin(radians(EL)),cos(radians(EL))
#        file, height of the back in metres, coat: hue, saturation, value; without these parts; clips: name -> pictures
KIND={'ox':('bull.glb',1.38,(.52,.80,2.3),('ring','metal'),{'walk':('Walk',14),'idle':('Idle',8),'graze':('Graze',10)}),
'donkey':('donkey.glb',1.12,(.5,.85,.80),(),{'walk':('Walk',14),'idle':('Idle',8),'graze':('Graze',8)}),
'sheep':('sheep.glb',.70,(.5,1.5,.62),(),{'walk':('Walk',12),'idle':('Idle',6),'graze':('Graze',10)}),
'ram':('ram.glb',.76,(.5,1.6,.50),(),{'walk':('Walk',12),'idle':('Idle',6),'graze':('Graze',8)})}
who=sys.argv[sys.argv.index('--')+1];f,back,coat,drop,CL=KIND[who];out=ROOT/f'output/animal-{who}/out';out.mkdir(parents=True,exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True);s=bpy.context.scene;bpy.ops.import_scene.gltf(filepath=str(ROOT/'assets/animals'/f));s.render.fps=30
arm=next(o for o in s.objects if o.type=='ARMATURE');ME=[o for o in s.objects if o.type=='MESH' and o.parent];import bmesh
for o in list(s.objects):
    if o.type=='MESH' and o not in ME:print('SAY without',o.name);bpy.data.objects.remove(o)
for o in ME:
    print('SAY',o.name,[m.name for m in o.data.materials]);bad=[i for i,m in enumerate(o.data.materials) if m and any(d in m.name.lower() for d in drop)]
    if bad:bm=bmesh.new();bm.from_mesh(o.data);bmesh.ops.delete(bm,geom=[f for f in bm.faces if f.material_index in bad],context='FACES');bm.to_mesh(o.data);bm.free()
for m in {m for o in ME for m in o.data.materials if m}:
    print('SAY material',m.name)
    b=next((n for n in m.node_tree.nodes if n.type=='BSDF_PRINCIPLED'),None)
    if not b or not m.name.startswith(('Coat','Hair')):continue
    t=m.node_tree;N=lambda k:t.nodes.new('ShaderNode'+k);c=b.inputs['Base Color'];h=N('HueSaturation');h.inputs['Hue'].default_value,h.inputs['Saturation'].default_value,h.inputs['Value'].default_value=coat
    if c.links:t.links.new(c.links[0].from_socket,h.inputs['Color'])
    else:h.inputs['Color'].default_value=c.default_value
    co=N('TexCoord');no=N('TexNoise');no.inputs['Scale'].default_value=5;no.inputs['Detail'].default_value=8;t.links.new(co.outputs['Generated'],no.inputs['Vector']);r=N('MapRange');r.inputs[1].default_value,r.inputs[2].default_value,r.inputs[3].default_value,r.inputs[4].default_value=.35,.68,.70,1.18;t.links.new(no.outputs[0],r.inputs[0]);x=N('MixRGB');x.blend_type='MULTIPLY';x.inputs[0].default_value=1;t.links.new(h.outputs[0],x.inputs[1]);t.links.new(r.outputs[0],x.inputs[2]);t.links.new(x.outputs[0],c);b.inputs['Roughness'].default_value=.9
dg=bpy.context.evaluated_depsgraph_get()
def pose(act,t):
    if not arm.animation_data:arm.animation_data_create()
    arm.animation_data.action=act
    if hasattr(arm.animation_data,'action_slot') and act.slots:arm.animation_data.action_slot=act.slots[0]
    fr=act.frame_range[0]+t*(act.frame_range[1]-act.frame_range[0]);s.frame_set(int(fr),subframe=fr-int(fr));dg.update();O=[]
    for o in ME:
        e=o.evaluated_get(dg);m=bpy.data.meshes.new_from_object(e,depsgraph=dg);m.transform(o.matrix_world);O.append(m)
    return O
pts=lambda O:np.concatenate([(lambda a:(m.vertices.foreach_get('co',a),a.reshape(-1,3))[1])(np.empty(len(m.vertices)*3,'f4')) for m in O])
act=lambda n:next(a for a in bpy.data.actions if a.name.split('.')[0]==n)
V=pts(pose(act('Idle'),0));z0=V[:,2].min();mid=np.median(V[:,1]);cx=float((V[:,0].min()+V[:,0].max())/2);belly=V[np.abs(V[:,1]-mid)<.12*np.ptp(V[:,1])];K=back/float(belly[:,2].max()-z0);head=1 if V[V[:,2]>np.percentile(V[:,2],97)][:,1].mean()>mid else -1
print('SAY size factor',round(K,3),'looks to',"+y" if head>0 else '-y','length m',round(float(np.ptp(V[:,1])*K),2))
FIX=Matrix.Rotation(pi if head>0 else 0,4,'Z')@Matrix.Scale(K,4)@Matrix.Translation((-cx,-float(mid),-float(z0)))          # looks to -y like the people, metres, feet on the ground
FR={};ST={}
for c,(a_,n) in CL.items():
    a=act(a_);sec=(a.frame_range[1]-a.frame_range[0])/30;L=[pose(a,k/n) for k in range(n)]
    for O in L:
        for m in O:m.transform(FIX)
    Q=[pts(O) for O in L];FR[c]=L;st=0.
    if c=='walk':
        sp=[]
        for k in range(n):
            q0,q1=Q[k],Q[(k+1)%n];low=(q0[:,2]<.03*back)&(q1[:,2]<.03*back);d=q1[low,1]-q0[low,1]
            if low.sum()>20:sp.append(float(np.percentile(d,70)))
        st=float(np.median(sp))*n
    ST[c]=(sec,st);print('SAY',c,n,'pictures',round(sec,2),'s, stride m',round(st,2))
A=np.concatenate([pts(O) for L in FR.values() for O in L]);rad=float(np.hypot(A[:,0],A[:,1]).max());hi=float(A[:,2].max());wx=rad*SC*P;up=(rad*GY+hi*GZ)*SC*P;dn=rad*GY*SC*P;FOOT=int(dn)+6;C=int(ceil(max(2*wx+12,up+FOOT+6)/2)*2)
s.render.engine='CYCLES';p=bpy.context.preferences.addons['cycles'].preferences
for kind in('OPTIX','CUDA','HIP','METAL','ONEAPI'):          # the fastest card there is; without one the processor does it, slowly
 try:p.compute_device_type=kind;p.refresh_devices()
 except TypeError:continue
 if any(d.type==kind for d in p.devices):break
else:kind=''
for d in p.devices:d.use=d.type==kind
s.cycles.device='GPU' if kind else 'CPU'
s.cycles.max_bounces=4;s.view_settings.view_transform='AgX';s.view_settings.look='AgX - Medium High Contrast';s.view_settings.exposure=.30
s.world=bpy.data.worlds.new('w');s.world.use_nodes=True;b=s.world.node_tree.nodes['Background'];b.inputs[0].default_value=(.58,.66,.82,1);b.inputs[1].default_value=.9
bpy.ops.object.light_add(type='SUN');l=bpy.context.object;l.rotation_euler=Vector((1,.45,-1.12)).to_track_quat('-Z','Y').to_euler();l.data.energy=6.4;l.data.color=(1,.82,.58);l.data.angle=radians(3)
for o in ME:o.hide_render=True
bpy.ops.object.camera_add();cam=bpy.context.object;s.camera=cam;cam.data.type='ORTHO';cam.data.sensor_fit='HORIZONTAL';cam.data.clip_end=400;e=radians(90-EL);cam.location=(0,-90*sin(e),90*cos(e));cam.rotation_euler=(e,0,0)
J=[(c,d,k) for c in FR for d in range(8) for k in range(len(FR[c]))];SX,SY=G['shadow'];h_=hi*SC*P;DW=int(ceil((2*wx+h_*SX+24)/4)*2);DD=int(wx*GY/2)+6;DH=int((wx+h_*SY)*GY/2)+6+DD;DX=int(wx/2)+6;R=s.render;R.film_transparent=True;R.image_settings.file_format='PNG';R.image_settings.color_mode='RGBA'
BK=bpy.data.materials.new('dark');BK.use_nodes=True;BK.node_tree.nodes.clear();em=BK.node_tree.nodes.new('ShaderNodeEmission');em.inputs[0].default_value=(0,0,0,1);BK.node_tree.links.new(em.outputs[0],BK.node_tree.nodes.new('ShaderNodeOutputMaterial').inputs[0])
def lay(w,h,foot,shadow,name):
    N=min(4096//w,len(J));rows=-(-len(J)//N);col=bpy.data.collections.new(name);s.collection.children.link(col);root=bpy.data.objects.new('r'+name,None);col.objects.link(root);q=2 if shadow else 1
    for i,(c,d,k) in enumerate(J):
        x=((i%N-N/2)*w+(DX if shadow else w/2))*q/P;y=((rows/2-i//N-1)*h+foot)*q/P/GY;M=Matrix.Translation((x,y,0))@(Matrix(((1,0,SX,0),(0,1,SY,0),(0,0,.0001,0),(0,0,0,1))) if shadow else Matrix.Identity(4))@Matrix.Rotation(radians(45*d+TURN),4,'Z')@Matrix.Scale(SC,4)
        for m in FR[c][k]:
            o=bpy.data.objects.new('p',m);col.objects.link(o)
            if shadow:o.parent=root;o.matrix_parent_inverse=M
            else:o.matrix_world=M
    s.view_layers[0].material_override=BK if shadow else None;s.cycles.samples=8 if shadow else G['samples'];s.cycles.use_denoising=not shadow;R.resolution_x=N*w;R.resolution_y=rows*h;cam.data.ortho_scale=N*w*q/P;R.filepath=str(out/(name+'.png'));bpy.ops.render.render(write_still=True);col.hide_render=True;return N
n1=lay(C,C,FOOT,False,'raw');n2=lay(DW,DH,DD,True,'raw-dark')
json.dump({'jobs':J,'cell':C,'cols':n1,'foot':FOOT,'dark':[DW,DH,n2,DX,DH-DD],'clips':{c:{'n':len(FR[c]),'seconds':ST[c][0],'stride':ST[c][1]*SC} for c in FR},'px':P,'who':who},open(out/'raw.json','w'));print('SAY drawn',who,len(J),C)

import bpy,bmesh,sys,time,random
import numpy as np
from pathlib import Path
# Dresses one person from a recipe and simulates one movement. Called by studio/make.py.
import json
here=Path(__file__).resolve().parent;T0=time.time();A=sys.argv[sys.argv.index('--')+1:];work=Path(A[0]);clip=A[1];RC=json.loads((work/'recipe.json').read_text(encoding='utf8'));who='soldier' if RC.get('kit')=='soldier' else 'person'
exec(compile((here/'motion.py').read_text(),'motion.py','exec'))
root=here.parents[1]/'assets'/'characters';WEAR=RC.get('wear',{});TOOLS=RC.get('tools',{}).get(clip,[])
bpy.ops.wm.open_mainfile(filepath=str(work/'body.blend'))
s=bpy.context.scene;s.render.fps=30;C=bpy.context;body=bpy.data.objects['Human'];rig=bpy.data.objects['Human.rig'];TX=root/'tex'
RAID='torch' in TOOLS and clip=='walk';BEAM=clip=='beam';STRIKE=clip=='strike';SHOOT=clip=='shoot';BASKET=clip=='basket';OUT=clip
if BEAM:clip='carry'
if STRIKE:clip='hammer'
if clip in('thrust','shoot','die','take'):clip='idle'
if BASKET:clip='walk'
THRUST=OUT=='thrust'
SOL=who=='soldier';Z=body.dimensions.z/1.75;W=min(1,Z*1.04)
bone=lambda n:rig.data.bones[n]
# ---------- body mesh without helpers ----------
g=body.vertex_groups['body'].index;keep=[any(x.group==g for x in v.groups) for v in body.data.vertices]
skin=body.copy();skin.data=body.data.copy();s.collection.objects.link(skin);skin.name='Skin'
if skin.data.shape_keys:
 skin.shape_key_add(name='mix',from_mix=True);co=np.empty(len(skin.data.vertices)*3,'f4');skin.data.shape_keys.key_blocks['mix'].data.foreach_get('co',co);skin.shape_key_clear();skin.data.vertices.foreach_set('co',co);skin.data.update()
for m in list(skin.modifiers):
 if m.type=='MASK':skin.modifiers.remove(m)
EARS=OUT=='basket' and RC.get('basket_way','belly') not in('hand','head','lug')
GRIPS={'Left':EARS or 'torch' in TOOLS or 'shield' in TOOLS or 'bow' in TOOLS or OUT in('shoot','hammer') or (OUT=='basket' and RC.get('basket_way') in('hand','lug')),'Right':EARS or (OUT=='basket' and RC.get('basket_way')=='lug') or any(t in TOOLS for t in('axe','sword','hammer','stick')) or OUT in('hammer','strike','shoot','carry')}
RH={'hammer':(.0155,.0155),'strike':(.012,.014),'shoot':(.013,.007),'walk':(.013,.0135),'carry':(.013,.0155),'basket':(.0095,.0095) if EARS else (.0085,.013)}.get(OUT,(.013,.014))          # thickness of what left and right hold
KN={};GC={};HD={};HANDS={}
def joint(n):
 g_=body.vertex_groups[n].index;c=[v.co for v in skin.data.vertices if any(x.group==g_ and x.weight>.5 for x in body.data.vertices[v.index].groups)];return sum(c,Vector())/len(c)
for sd,l_ in(('Left','l'),('Right','r')):
 J={f:[joint(f'joint-{l_}-finger-{f}-{i}') for i in(1,2,3,4)] for f in(1,2,3,4,5)};kn=(J[2][0]-J[5][0]).normalized();hd_=(sum((J[f][0] for f in(2,3,4,5)),Vector())/4-joint(f'joint-{l_}-hand')).normalized()
 nat=J[3][3]-J[3][0];d0=(J[3][1]-J[3][0]).normalized();pn=hd_.cross(kn).normalized();pn=pn if (nat-d0*nat.dot(d0)).dot(pn)>0 else -pn
 KN[sd]=kn;HD[sd]=hd_;GC[sd]=sum((J[f][0] for f in(2,3,4,5)),Vector())/4+pn*(.0185*W+RH[sd=='Right'])+hd_*(-.019)*W
 ax_=hd_.cross(pn).normalized();grip=GRIPS[sd];side=1 if sd=='Left' else -1
 hv_=[v for v in skin.data.vertices if keep[v.index] and v.co.x*side>0 and (v.co-J[3][0]).length<.16]
 own={}
 for v in hv_:
  best=None
  for f in(1,2,3,4,5):
   for i in(0,1,2):
    a_,b_=J[f][i],J[f][i+1];t_=(v.co-a_).dot(b_-a_)/(b_-a_).length_squared;q_=a_+(b_-a_)*max(0,min(1.3,t_));d_=(v.co-q_).length
    if best is None or d_<best[0]:best=(d_,f,i,t_)
  if best[0]<.02*W:own[v.index]=best[1:]
 HANDS[sd]=(J,own,ax_,pn)
def finger(sd,f,angles,axis,first=0):
 """bends one finger at its own joints, with soft transitions"""
 J,own,_,_=HANDS[sd];jt=[x.copy() for x in J[f]]
 for i,an in zip(range(first,3),angles):
  T_=Matrix.Translation(jt[i])@Matrix.Rotation(an,4,axis)@Matrix.Translation(-jt[i])
  for ix,(ff,seg,t_) in own.items():
   if ff!=f:continue
   v=skin.data.vertices[NEW[ix]]
   if seg>i or (seg==i and t_>=.12):v.co=T_@v.co
   elif seg==i and t_>-.12:v.co=v.co.lerp(T_@v.co,(t_+.12)/.24)
  for m_ in range(i+1,4):jt[m_]=T_@jt[m_]
 return jt
def turns(axis,deg):
 """many turns about one axis at once, as 3x3 tables"""
 k=np.array(axis,float);k/=np.linalg.norm(k);K=np.array([[0,-k[2],k[1]],[k[2],0,-k[0]],[-k[1],k[0],0]]);r=np.radians(np.asarray(deg,float))[:,None,None];return np.eye(3)+np.sin(r)*K+(1-np.cos(r))*(K@K)
def thumb(sd,BM,k_,f1,f2):
 """moves the thumb at its root and bends it; ball and web follow evenly"""
 J,own,ax_,pn=HANDS[sd];q_=BM.to_quaternion();o0=J[1][0]
 was={v.index:v.co.copy() for v in skin.data.vertices if (v.co-o0).length<.16}
 for ix,(ff,seg,t_) in own.items():
  if ff==1:v=skin.data.vertices[NEW[ix]];w_=1 if seg>0 else max(0,min(1,(t_+.15)/.9));w_=w_*w_*(3-2*w_);v.co=o0+Quaternion().slerp(q_,w_)@(v.co-o0)
 keep_=J[1];J[1]=[o0]+[o0+BM@(x-o0) for x in J[1][1:]];finger(sd,1,[radians(f1),radians(f2)],k_,1);J[1]=keep_
 # the ball of the thumb and the web follow evenly between the thumb and the still part of the hand
 mine={NEW[ix]:q for ix,q in own.items()};m0,m1=J[1][0],J[1][1];md=m1-m0;free=set()
 for i_,co in was.items():
  q=mine.get(i_)
  if q and (q[0]!=1 or q[1]>0) and (q[1]>0 or q[2]>(.25 if q[0]==1 else .05)):continue
  t_=max(-.1,min(1.15,(co-m0).dot(md)/md.length_squared))
  if (co-m0-md*t_).length<.043*W:free.add(i_)
 near={i_:[] for i_ in free}
 for e_ in skin.data.edges:
  a_,b_=e_.vertices
  if a_ in free:near[a_].append(b_)
  if b_ in free:near[b_].append(a_)
 off={i_:(skin.data.vertices[i_].co-was[i_] if i_ in was else Vector()) for i_ in set(free)|{x for l_ in near.values() for x in l_}}
 for _ in range(140):
  for i_ in free:
   if near[i_]:off[i_]=sum((off[x] for x in near[i_]),Vector())/len(near[i_])
 for i_ in free:skin.data.vertices[i_].co=was[i_]+off[i_]
def close_hand(sd,a_h,rh):
 """tries every natural pose of each finger and keeps the one whose pads lie best on the handle, without going into it"""
 J,own,ax_,pn=HANDS[sd];c=np.array(GC[sd]);ah=np.array(a_h.normalized());told=[];U=np.linspace(0,1,6)
 def far(p,q):                                               # distance of points along one bone from the middle of the handle
  x=p[...,None,:]+(q-p)[...,None,:]*U[:,None]-c;return np.linalg.norm(x-(x@ah)[...,None]*ah,axis=-1)
 def cost(d,goal,inside):return np.where(d<goal,inside*(goal-d)**2,(d-goal)**2)
 for f in(2,3,4,5):
  rf=(.0070,.0068,.0062,.0052)[f-2]*W;j=[np.array(x) for x in J[f]];A0,A1,A2=[x.ravel() for x in np.meshgrid(np.arange(45 if EARS and f in(2,5) else 35 if (STRIKE or OUT=='hammer') and f==2 else 0,90,5),np.arange(0,106,5),np.arange(0,76,5),indexing='ij')]      # the index finger closes round a sword like the others, it never points along it
  R0=turns(ax_,A0);R1=turns(ax_,A0+A1);R2=turns(ax_,A0+A1+A2);p1=j[0]+R0@(j[1]-j[0]);p2=p1+R1@(j[2]-j[1]);p3=p2+R2@(j[3]-j[2]);g_=rh+rf
  e=cost(far(p1,p2),g_,5).mean(1)+1.4*cost(far(p2,p3),g_,5).mean(1)+np.where(far(j[0]*np.ones_like(p1),p1)[:,3:]<g_-.003,1,0).mean(1)*4e-5+3e-9*(A2-.62*A1)**2+4e-9*(A0-(50 if rh<.025 else 30))**2
  m_=int(e.argmin());an=[radians(float(x[m_])) for x in(A0,A1,A2)];finger(sd,f,an,ax_);told.append([round(degrees(x)) for x in an]+[round(1000*float(np.abs(far(p2[m_],p3[m_])-g_).mean()),1)])
 # thumb: its root swings across the palm and towards the fingers, then two joints close
 j=[np.array(x) for x in J[1]];ta=np.cross(j[2]-j[1],j[3]-j[2]);ta=ta if np.linalg.norm(ta)>1e-6 else np.array(KN[sd]);ta/=np.linalg.norm(ta);best=None;rt=.0098*W;g_=rh+rt
 F1,F2=[x.ravel() for x in np.meshgrid(np.arange(-10,61,5),np.arange(-5,76,5),indexing='ij')]
 for o_ in range(-48,49,8):
  for u_ in range(-32,33,8):
   B_=turns(HD[sd],[o_])[0]@turns(KN[sd],[u_])[0];b1=j[0]+B_@(j[1]-j[0])
   for s_ in range(-60,61,20):                                # the thumb also rolls about its own length
    B3=turns(b1-j[0],[s_])[0]@B_;k_=B3@ta;p2=b1+turns(k_,F1)@(B3@(j[2]-j[1]));p3=p2+turns(k_,F1+F2)@(B3@(j[3]-j[2]))
    e=1.5*cost(far(p2,p3),g_,5).mean(1)+cost(far(b1*np.ones_like(p2),p2),g_+.003,6).mean(1)*.5+cost(np.minimum(far(j[0]*np.ones(3),b1),g_),g_,5).mean()+2.2e-9*(o_*o_+u_*u_+.7*s_*s_)+4e-9*(F1-F2*.6)**2
    m_=int(e.argmin())
    if best is None or e[m_]<best[0]:best=(float(e[m_]),B3,k_,float(F1[m_]),float(F2[m_]),(o_,u_,s_),float(np.abs(far(p2[m_],p3[m_])-g_).mean()))
 _,B3,k_,f1,f2,how,gap=best;thumb(sd,Matrix(B3.tolist()),Vector(k_.tolist()),f1,f2)
 print('SAY hand',sd,'fingers',told,'thumb',how,f1,f2,'gap mm',round(gap*1000,1))
NEW={};n_=0
for i,k in enumerate(keep):
 if k:NEW[i]=n_;n_+=1
bm=bmesh.new();bm.from_mesh(skin.data);bm.verts.ensure_lookup_table();bmesh.ops.delete(bm,geom=[v for v in bm.verts if not keep[v.index]],context='VERTS');bm.to_mesh(skin.data);bm.free();body.hide_render=True
for sd in HANDS:                                            # the body stands with fingers spread: bring them together first
 J_,_,_,pn_=HANDS[sd];fl_=lambda v:(v-pn_*v.dot(pn_)).normalized();m_=fl_(J_[3][2]-J_[3][0])
 for f in(2,4,5):
  d_=fl_(J_[f][2]-J_[f][0]);an_=atan2(d_.cross(m_).dot(pn_),d_.dot(m_));J_[f]=finger(sd,f,[an_*(.80,0,.80,.86)[f-2]],pn_)
# an archer's hand: three fingers hook the string at the first joint, one above the arrow, two below; the back of the hand stays flat
HOOK={2:(12,70,50),3:(8,80,50),4:(14,74,48),5:(38,72,30)};OPEN=None
def posed(j,angles,axis):
 jt=[x.copy() for x in j]
 for i,an in enumerate(angles):
  T_=Matrix.Translation(jt[i])@Matrix.Rotation(radians(an),4,axis)@Matrix.Translation(-jt[i])
  for m_ in range(i+1,4):jt[m_]=T_@jt[m_]
 return jt
if SHOOT:
 hk_=[posed(HANDS['Right'][0][f],HOOK[f],HANDS['Right'][2]) for f in(2,3)];GC['Right']=sum((j[2]+((j[1]+j[3])/2-j[2]).normalized()*(.0080*W+.0034) for j in hk_),Vector())/2
def coords():a=np.empty(len(skin.data.vertices)*3,'f4');skin.data.vertices.foreach_get('co',a);return a
def resting(sd,g_):
 for f in(2,3,4,5):finger(sd,f,[radians(a_) for a_ in((15,21,27,33)[f-2]+g_.uniform(-4,4),(27,33,39,44)[f-2]+g_.uniform(-5,5),(14,18,21,23)[f-2]+g_.uniform(-3,3))],HANDS[sd][2])
def tuck(sd,out_,across,f1,f2):
 sg=1 if sd=='Left' else -1;J_=HANDS[sd][0];ta_=(J_[1][2]-J_[1][1]).cross(J_[1][3]-J_[1][2]);ta_=ta_.normalized() if ta_.length>1e-6 else KN[sd].copy();BT=Matrix.Rotation(radians(out_*sg),3,HD[sd])@Matrix.Rotation(radians(across*sg),3,KN[sd]);thumb(sd,BT,BT@ta_,f1,f2)
for sd in HANDS:
 if not GRIPS[sd]:
  if STRIKE:                                               # a fighter's free hand is a loose fist, the thumb over the fingers
   for f in(2,3,4,5):finger(sd,f,[radians(a_) for a_ in(52+4*(f-2),72+3*(f-2),38)],HANDS[sd][2])
   tuck(sd,20,8,30,30)
  elif OUT in('basket','carry') and not(sd=='Left' and(OUT=='carry' or RC.get('basket_way')=='head')) and RC.get('basket_way')!='hand':
   for f in(2,3,4,5):finger(sd,f,[radians(a_) for a_ in(24+5*(f-2),34+5*(f-2),20)],HANDS[sd][2])
  else:                                                     # at rest: index finger loosest, little finger most bent, the thumb beside the index finger
   g_=random.Random(str(RC.get('name'))+sd)
   for f in(2,3,4,5):finger(sd,f,[radians(a_) for a_ in((15,21,27,33)[f-2]+g_.uniform(-4,4),(27,33,39,44)[f-2]+g_.uniform(-5,5),(14,18,21,23)[f-2]+g_.uniform(-3,3))],HANDS[sd][2])
   sg=1 if sd=='Left' else -1;J_=HANDS[sd][0];ta_=(J_[1][2]-J_[1][1]).cross(J_[1][3]-J_[1][2]);ta_=ta_.normalized() if ta_.length>1e-6 else KN[sd].copy();BT=Matrix.Rotation(radians(22*sg),3,HD[sd])@Matrix.Rotation(radians(20*sg),3,KN[sd]);thumb(sd,BT,BT@ta_,6,16)
print('SAY skin',[round(x,2) for x in skin.dimensions],'height factor',round(Z,3))
def mesh_obj(n,verts,faces):
 me=bpy.data.meshes.new(n);me.from_pydata(verts,[],faces);o=bpy.data.objects.new(n,me);s.collection.objects.link(o);return o
def active(o):
 bpy.ops.object.select_all(action='DESELECT');o.select_set(True);C.view_layer.objects.active=o
# ---------- materials ----------
def material(n,kind,tint=(1,1,1),scale=6,rough=None,metal=0,bump=.6,sat=1.,val=1.):
 m=bpy.data.materials.new(n);m.use_nodes=True;t=m.node_tree;b=t.nodes['Principled BSDF'];N=lambda k:t.nodes.new('ShaderNode'+k)
 at=N('Attribute');at.attribute_name='rest';mp=N('VectorMath');mp.operation='SCALE';mp.inputs['Scale'].default_value=scale;t.links.new(at.outputs['Vector'],mp.inputs[0])
 def tex(p,nc):
  x=N('TexImage');x.image=bpy.data.images.load(str(p),check_existing=True);x.projection='BOX';x.projection_blend=.25
  if nc:x.image.colorspace_settings.name='Non-Color'
  t.links.new(mp.outputs[0],x.inputs[0]);return x
 F={'linen':'rough_linen','wool':'poly_wool_herringbone','sack':'hessian_230'}
 if kind in F:d,nr,r=[TX/f'{F[kind]}_{q}.jpg' for q in('diff','nor_gl','rough')]
 else:
  D=TX/{'mail':'Chainmail004','iron':'Metal049A','leather':'Leather037'}[kind];f=lambda q:next(D.glob(f'*_{q}.jpg'));d,nr,r=f('Color'),f('NormalGL'),f('Roughness')
 c=tex(d,0);hs=N('HueSaturation');hs.inputs['Saturation'].default_value=sat;hs.inputs['Value'].default_value=val;t.links.new(c.outputs[0],hs.inputs['Color']);mu=N('MixRGB');mu.blend_type='MULTIPLY';mu.inputs[0].default_value=1;t.links.new(hs.outputs[0],mu.inputs[1]);mu.inputs[2].default_value=(*tint,1)
 no=N('TexNoise');no.inputs['Scale'].default_value=5;no.inputs['Detail'].default_value=5;t.links.new(at.outputs['Vector'],no.inputs[0]);rm=N('MapRange');rm.inputs[1].default_value=.3;rm.inputs[2].default_value=.7;rm.inputs[3].default_value=.68;rm.inputs[4].default_value=1.12;t.links.new(no.outputs[0],rm.inputs[0]);m2=N('MixRGB');m2.blend_type='MULTIPLY';m2.inputs[0].default_value=1;t.links.new(mu.outputs[0],m2.inputs[1]);t.links.new(rm.outputs[0],m2.inputs[2]);t.links.new(m2.outputs[0],b.inputs[0])
 nm=N('NormalMap');nm.inputs[0].default_value=bump;t.links.new(tex(nr,1).outputs[0],nm.inputs[1]);t.links.new(nm.outputs[0],b.inputs['Normal'])
 if rough is None:t.links.new(tex(r,1).outputs[0],b.inputs['Roughness'])
 else:b.inputs['Roughness'].default_value=rough
 b.inputs['Metallic'].default_value=metal;return m
def battered(m,rim,wood=(.21,.125,.065)):
 """years of use: long scratches down to the wood, knocks, dirt towards the rim and round the boss"""
 t=m.node_tree;b=t.nodes['Principled BSDF'];N=lambda k:t.nodes.new('ShaderNode'+k);L_=t.links.new;src=b.inputs[0].links[0].from_socket;at=N('Attribute');at.attribute_name='rest'
 def noise(scale,sc,rot,lo,hi,det=3):
  mp=N('Mapping');mp.inputs['Scale'].default_value=sc;mp.inputs['Rotation'].default_value=(0,0,rot);L_(at.outputs['Vector'],mp.inputs[0]);n_=N('TexNoise');n_.inputs['Scale'].default_value=scale;n_.inputs['Detail'].default_value=det;L_(mp.outputs[0],n_.inputs[0]);mr=N('MapRange');mr.inputs[1].default_value=lo;mr.inputs[2].default_value=hi;L_(n_.outputs[0],mr.inputs[0]);return mr.outputs[0]
 def mix(kind,fac,a,c):
  x=N('MixRGB');x.blend_type=kind;L_(fac,x.inputs[0]);L_(a,x.inputs[1]);x.inputs[2].default_value=(*c,1);return x.outputs[0]
 def both(op,a,c):
  x=N('Math');x.operation=op;L_(a,x.inputs[0]);L_(c,x.inputs[1]) if not isinstance(c,(int,float)) else setattr(x.inputs[1],'default_value',c);return x.outputs[0]
 scr=both('MAXIMUM',noise(9,(1,14,1),.7,.655,.69),noise(8,(13,1,1),.25,.67,.70));kn=noise(26,(1,1,1),0,.665,.70,2);bare=both('MAXIMUM',scr,kn)
 le=N('VectorMath');le.operation='LENGTH';L_(at.outputs['Vector'],le.inputs[0]);ed=N('MapRange');ed.inputs[1].default_value=rim*.62;ed.inputs[2].default_value=rim*1.02;L_(le.outputs['Value'],ed.inputs[0]);dirt=both('MULTIPLY',ed.outputs[0],noise(7,(1,1,1),0,.25,.62))
 c1=mix('MIX',both('MULTIPLY',bare,.85),src,wood);c2=mix('MULTIPLY',both('MULTIPLY',dirt,.75),c1,(.42,.34,.26));L_(mix('MULTIPLY',both('MULTIPLY',noise(4,(1,1,1),0,.35,.7),.35),c2,(.62,.56,.48)),b.inputs[0]);return m
def flat(n,c,r=.6,metal=0):
 m=bpy.data.materials.new(n);m.use_nodes=True;b=m.node_tree.nodes['Principled BSDF'];b.inputs[0].default_value=(*c,1);b.inputs['Roughness'].default_value=r;b.inputs['Metallic'].default_value=metal;return m
LEATHER=material('leather','leather',(.62,.42,.28),5,val=1.1);BRASS=flat('brass',(.80,.50,.16),.28,1);IRON=material('iron','iron',(.62,.63,.68),4,rough=.42,metal=1,val=1.0);WOOD=flat('wood',(.26,.14,.06),.7)
def rest(o):
 while 'rest' in o.data.attributes:o.data.attributes.remove(o.data.attributes['rest'])
 a=o.data.attributes.new('rest','FLOAT_VECTOR','POINT');co=np.empty(len(o.data.vertices)*3,'f4');o.data.vertices.foreach_get('co',co);a.data.foreach_set('vector',co)
# ---------- garment shells ----------
arm=bone('LeftArm');ad=(arm.tail_local-arm.head_local).normalized()
fore=bone('LeftForeArm');fd=(fore.tail_local-fore.head_local).normalized();LA=(arm.tail_local-arm.head_local).length
LONG=lambda sl:sl>LA+.02
flip=lambda v,sg:Vector((v.x*sg,v.y,v.z))
def PIECES(sl,sg,inflate,cuff):return [(flip(arm.head_local,sg),flip(ad,sg),LA,.058*W+inflate,.054*W+inflate),(flip(arm.tail_local,sg),flip(fd,sg),sl-LA+.03*W,.054*W+inflate,.046*W+inflate+cuff)]
HIPS=RC.get('hips',1);WAIST=RC.get('waist',1)
def shell(n,inflate,hem,sleeve,flare,voxel=.016,neck=.074,cuff=.014):
 """a loose shell round the body, opened at neck, sleeves and hem"""
 bm=bmesh.new();bm.from_mesh(skin.data);dl=bm.verts.layers.deform.active;G=[skin.vertex_groups[k].index for k in('LeftForeArm','RightForeArm','LeftHand','RightHand','LThumb','RThumb','LeftFingerBase','RightFingerBase','LeftHandFinger1','RightHandFinger1','Head','Neck1','LeftFoot','RightFoot','LeftToeBase','RightToeBase')]
 bmesh.ops.delete(bm,geom=[v for v in bm.verts if sum(v[dl].get(i,0) for i in G)>.6 or v.co.z<.60*Z],context='VERTS');bm.normal_update()
 # cloth spans from high spot to high spot: hollows between chest, ribs and shoulder blades are bridged, so no muscles show
 from mathutils.bvhtree import BVHTree
 bv_=BVHTree.FromBMesh(bm);tr=[v for v in bm.verts if .97*Z<v.co.z<arm.head_local.z+.02 and abs(v.co.x)<.185*W and not v.is_boundary]
 for _ in range(45):bmesh.ops.smooth_vert(bm,verts=tr,factor=.5,use_axis_x=True,use_axis_y=True,use_axis_z=False)
 for _ in range(2):
  for v in tr:
   q_,n_,_i,d_=bv_.find_nearest(v.co)
   if q_ is not None and (v.co-q_).dot(n_)<0:v.co=q_.copy()
  bmesh.ops.smooth_vert(bm,verts=tr,factor=.3,use_axis_x=True,use_axis_y=True,use_axis_z=True)
 bm.normal_update()
 for v in bm.verts:v.co+=v.normal*inflate
 bmesh.ops.holes_fill(bm,edges=[e for e in bm.edges if e.is_boundary],sides=0)
 me=bpy.data.meshes.new(n);bm.to_mesh(me);bm.free();o=bpy.data.objects.new(n,me);s.collection.objects.link(o)
 FD=WEAR['tunic'].get('folds') if n=='Tunic' else None;hip=.965*Z;top=1.12*Z;R=168 if FD else 48;V=[];F=[]                       # skirt and loose waist
 prof=[(hem-.03,(.205+flare)*W,(.165+flare)*W),(hip,.192*W*HIPS+inflate,.142*W*HIPS+inflate),(top,.168*W*WAIST+inflate,.125*W*WAIST+inflate),(1.19*Z,.163*W*WAIST+inflate,.118*W*WAIST+inflate),(1.36*Z,.085*W,.055*W)]
 if FD:                                                   # a gathered skirt: folds begin under the belt and grow deeper towards the hem, no two alike
  z0,a0,b0=prof[0];z1,a1,b1=prof[1];prof=[(z0+(z1-z0)*i/10,a0+(a1-a0)*i/10,b0+(b1-b0)*i/10) for i in range(10)]+prof[1:]
 for z,a,b in prof:
  for k in range(R):
   t=k/R*2*pi;m=1.
   if FD and z<hip:
    d_=((hip-z)/(hip-hem))**.8;fr=abs((t-1.5*pi+pi)%(2*pi)-pi);ap=.35+.65*min(1,max(0,(fr-.55)/.4)) if WEAR['tunic'].get('apron') else 1
    m=1+FD[1]*W/a*d_*ap*(sin(FD[0]*t+.7*sin(2*t+.6)+.5*sin(3*t))+.22*sin((FD[0]*2-1)*t+1.1))
   V.append((a*m*cos(t),b*m*sin(t)+.0,z))
 for i in range(len(prof)-1):
  for k in range(R):F.append((i*R+k,i*R+(k+1)%R,(i+1)*R+(k+1)%R,(i+1)*R+k))
 F+= [tuple(range(R))[::-1],tuple(range((len(prof)-1)*R,len(prof)*R))]
 k=mesh_obj('k',V,F);bm=bmesh.new();bm.from_mesh(k.data);bmesh.ops.recalc_face_normals(bm,faces=bm.faces);bm.to_mesh(k.data);bm.free()
 bm=bmesh.new();bm.from_mesh(o.data);bmesh.ops.recalc_face_normals(bm,faces=bm.faces);print('SAY open edges',sum(e.is_boundary for e in bm.edges));bm.to_mesh(o.data);bm.free()
 parts=[o,k]
 for sg in(-1,1):                                         # sleeves
  if LONG(sleeve):
   for a,d,L,r1,r2 in PIECES(sleeve,sg,inflate,cuff):bpy.ops.mesh.primitive_cone_add(vertices=24,radius1=r1,radius2=r2,depth=L,location=a+d*(L/2),rotation=d.to_track_quat('Z','Y').to_euler());parts.append(C.object)
   e_=Vector((arm.tail_local.x*sg,arm.tail_local.y,arm.tail_local.z));bpy.ops.mesh.primitive_uv_sphere_add(segments=20,ring_count=12,radius=.056*W+inflate,location=e_);parts.append(C.object);continue
  a=Vector((arm.head_local.x*sg,arm.head_local.y,arm.head_local.z));d=Vector((ad.x*sg,ad.y,ad.z));L=sleeve+.03*W
  bpy.ops.mesh.primitive_cone_add(vertices=24,radius1=.058*W+inflate,radius2=.064*W+inflate+cuff,depth=L,location=a+d*(L/2),rotation=d.to_track_quat('Z','Y').to_euler());parts.append(C.object)
 bpy.ops.object.select_all(action='DESELECT')
 for p in parts:p.select_set(True)
 C.view_layer.objects.active=o;bpy.ops.object.join();o.matrix_world=Matrix.Identity(4)

 print('SAY joined',n,len(o.data.vertices),[round(x,2) for x in o.bound_box[0][:]+o.bound_box[6][:]]);o.data.remesh_voxel_size=voxel;o.data.use_remesh_preserve_volume=True;bpy.ops.object.voxel_remesh()
 print('SAY remeshed',len(o.data.vertices),[round(x,2) for x in o.bound_box[0][:]+o.bound_box[6][:]]);bm=bmesh.new();bm.from_mesh(o.data)
 def cut(co,no,sg=0):
  ax=Vector((ad.x*sg,ad.y,ad.z));sh_=Vector((arm.head_local.x*sg,arm.head_local.y,arm.head_local.z));near_=lambda c:(c-sh_).dot(ax)>sleeve*.45 and ((c-sh_)-ax*(c-sh_).dot(ax)).length<.135*max(.8,W)+cuff and c.x*sg>.2*W;fs=[f for f in bm.faces if not sg or near_(f.calc_center_median())];vs={v for f in fs for v in f.verts};es={e for f in fs for e in f.edges};bmesh.ops.bisect_plane(bm,geom=list(vs)+list(es)+fs,plane_co=co,plane_no=no,clear_outer=True)
 cut((0,0,hem),(0,0,-1))
 def cut_long(sg):
  e_=flip(arm.tail_local,sg);d_=flip(fd,sg);far=lambda c:(c-e_).dot(d_)>(sleeve-LA)-.05 and ((c-e_)-d_*(c-e_).dot(d_)).length<.12*max(.8,W)+cuff and c.x*sg>.2*W
  fs=[f for f in bm.faces if far(f.calc_center_median())];bmesh.ops.bisect_plane(bm,geom=list({v for f in fs for v in f.verts})+list({e for f in fs for e in f.edges})+fs,plane_co=e_+d_*(sleeve-LA),plane_no=d_,clear_outer=True)
 for sg in(-1,1):
  if LONG(sleeve):cut_long(sg)
 for sg in(-1,1) if not LONG(sleeve) else ():cut(Vector((arm.head_local.x*sg,arm.head_local.y,arm.head_local.z))+Vector((ad.x*sg,ad.y,ad.z))*sleeve,(ad.x*sg,ad.y,ad.z),sg)
 nb=bone('Neck').head_local
 bmesh.ops.delete(bm,geom=[v for v in bm.verts if v.co.z>nb.z-.035*W and Vector((v.co.x,(v.co.y-nb.y)*1.05)).length<neck*W],context='VERTS')
 for _ in range(3):bmesh.ops.smooth_vert(bm,verts=bm.verts,factor=.5,use_axis_x=True,use_axis_y=True,use_axis_z=True)
 bd=[v for v in bm.verts if v.is_boundary]
 for _ in range(14):
  new={v:sum((e.other_vert(v).co for e in v.link_edges if e.is_boundary),Vector())/max(1,sum(e.is_boundary for e in v.link_edges)) for v in bd}
  for v,c in new.items():v.co=v.co.lerp(c,.5)
 # keep largest island
 seen=set();best=[]
 for v in bm.verts:
  if v in seen:continue
  st=[v];isl=[];seen.add(v)
  while st:
   q=st.pop();isl.append(q)
   for e in q.link_edges:
    w=e.other_vert(q)
    if w not in seen:seen.add(w);st.append(w)
  if len(isl)>len(best):best=isl
 print('SAY island',len(best),'of',len(bm.verts),'z',round(min(v.co.z for v in best),2),round(max(v.co.z for v in best),2));b_=set(best);bmesh.ops.delete(bm,geom=[v for v in bm.verts if v not in b_],context='VERTS');bm.to_mesh(o.data);bm.free();o.data.materials.clear()
 for p in o.data.polygons:p.use_smooth=True
 rest(o);return o
def skinned(o):
 """copy weights from the body, then follow the skeleton"""
 for vg in list(o.vertex_groups):o.vertex_groups.remove(vg)
 for b in rig.data.bones:o.vertex_groups.new(name=b.name)
 from mathutils.kdtree import KDTree
 vs=skin.data.vertices;kd=KDTree(len(vs));[kd.insert(v.co,v.index) for v in vs];kd.balance();nm={i:g.name for i,g in enumerate(skin.vertex_groups) if g.name in rig.data.bones}
 for v in o.data.vertices:
  w={}
  for co,i,d in kd.find_n(v.co,6):
   for g in vs[i].groups:
    if g.group in nm:w[nm[g.group]]=w.get(nm[g.group],0)+g.weight/(d+.01)
  t=sum(w.values()) or 1
  for k,x in w.items():
   if x/t>.02:o.vertex_groups[k].add([v.index],x/t,'REPLACE')
 a=o.modifiers.new('rig','ARMATURE');a.object=rig
from math import atan as math_atan
sh_top_=lambda a_:a_.head_local.z+.02
def cloth(o,pin,mass=.3,stiff=12,bend=.4,shrink=0,friction=6,dist=.006,qual=7,selfc=False,damp=4):
 vg=o.vertex_groups.new(name='pin')
 for v in o.data.vertices:
  w=pin(v.co)
  if w>0:vg.add([v.index],min(1,w),'REPLACE')
 m=o.modifiers.new('cloth','CLOTH');c=m.settings;c.vertex_group_mass='pin';c.mass=mass;c.quality=qual+5 if OUT in('strike','hammer') else qual;c.tension_stiffness=c.compression_stiffness=stiff;c.shear_stiffness=stiff*.5;c.bending_stiffness=bend;c.tension_damping=c.compression_damping=damp;c.bending_damping=.5;c.air_damping=(2.8 if OUT=='strike' else .8) if o.name.startswith('Cape') else 3.5 if OUT in('strike','hammer') else 1.5
 c.time_scale=max(.6,min(1.6,SEC/NS*25));c.shrink_min=shrink;c.pin_stiffness=1
 k=m.collision_settings;k.collision_quality=5 if OUT in('strike','hammer') else 3;k.friction=.3;k.distance_min=dist;k.use_self_collision=selfc;k.self_distance_min=.004
 m.point_cache.frame_start=1;m.point_cache.frame_end=END;return m
def collide(o,thick=.004):
 bpy.context.view_layer.objects.active=o;m=o.modifiers.new('hit','COLLISION');o.collision.thickness_outer=thick;o.collision.thickness_inner=.02;o.collision.cloth_friction=.25;o.collision.damping=.6
def rigid(o,b):
 o.parent=rig;o.parent_type='BONE';o.parent_bone=b;C.view_layer.update();o.matrix_world=o.matrix_world
 pb=bone(b);o.matrix_parent_inverse=(Matrix.Translation(Vector((0,pb.length,0))).inverted()@pb.matrix_local.inverted())
 return o
# ---------- motion ----------
def spread_(segs):
 """moments of the pictures: (from, to, pictures) with more of them where things are fast"""
 return [a+(b-a)*i/n for a,b,n in segs for i in range(n)]
if OUT in('hammer','strike','shoot','die','take'):KEEP=RC.get('frames',{}).get(OUT,{'die':126,'take':90,'hammer':52,'strike':58 if RC.get('strike_way')=='kill' else 86 if 'shield' in TOOLS else 53,'shoot':105}[OUT]);N=2*KEEP;TIMES=[i/KEEP for i in range(KEEP)]     # an even 30 pictures a second: fewer in the slow parts show as small jumps
else:
 _mv=json.loads((here.parent/'moves'/'moves.json').read_text());_mx=RC.get('idle','neutral_id') if OUT=='idle' else RC.get('carry_walk',RC.get('walk',{'s3_normal_walk':1})) if OUT!='walk' else RC.get('walk',{'s3_normal_walk':1});_mx={_mx:1.} if isinstance(_mx,str) else _mx
 KEEP=int(RC.get('frames',{}).get(OUT,24 if OUT=='idle' else max(24,min(44,round(30*sum(_mv[k]['seconds']*w for k,w in _mx.items())/sum(_mx.values()))))));N=KEEP*(1 if KEEP>=36 else 2);TIMES=[i/KEEP for i in range(KEEP)]
# every picture is played at exactly the moment it shows
AT=[int(round(t*N))%N for t in TIMES];TIMES=[a_/N for a_ in AT];assert len(set(AT))==KEEP and AT==sorted(AT),'two pictures of one moment';ONCE=OUT in('die','take') or(OUT=='strike' and RC.get('strike_way')=='kill');PRE=40 if ONCE else 22;LOOPS=1 if ONCE else 3;END=0
exec(compile((here/'puppet.py').read_text(encoding='utf8'),'puppet.py','exec'))
L,STEP,SEC=MAKE[OUT](N);print('SAY movement',OUT,'step',round(STEP,3),'seconds',round(SEC,2));print('SAY hands',{k:('bend max',round(max(b for b,_ in v)),'miss cm',round(100*max(m for _,m in v),1)) for k,v in BENDS.items()},'pictures',KEEP)
for sd in HANDS:
 if not GRIPS[sd]:continue
 if SHOOT and sd=='Right':
  a0_=coords();resting(sd,random.Random('open'));tuck(sd,22,20,6,16);OPEN=coords();skin.data.vertices.foreach_set('co',a0_)
  for f in HOOK:finger(sd,f,[radians(a_) for a_ in HOOK[f]],HANDS[sd][2])
  tuck(sd,30,34,22,34);skin.data.update();print('SAY archer hand');continue
 ax_=[(moved(q,sd+'Hand').inverted()@a_) for (q,h),a_ in zip(L,AXES.get(sd,[])) if a_ is not None] if len(AXES.get(sd,[]))>=N else [];rh=RH[sd=='Right']
 if OUT=='hammer' and ax_:                                 # the handle lies differently in the hand at the blow than while lifting: two grips that melt into each other
  a0_=coords();blow_=[a_ for i_,a_ in enumerate(ax_) if .56<(i_%N)/N<.71];lift_=[a_ for i_,a_ in enumerate(ax_) if not .52<(i_%N)/N<.76]
  if sd==sorted(HANDS)[0]:BLOW=a0_.copy()
  close_hand(sd,sum(blow_,Vector())/len(blow_),rh);b1_=coords();mv_=np.abs(b1_-a0_)>1e-7;BLOW[mv_]=b1_[mv_];skin.data.vertices.foreach_set('co',a0_)
  close_hand(sd,sum(lift_,Vector())/len(lift_),rh);n_=coords();keep_=~mv_&(np.abs(n_-a0_)>1e-7);BLOW[keep_]=BLOW[keep_];continue
 close_hand(sd,sum(ax_,Vector())/len(ax_) if ax_ else KN[sd],rh)
if OUT=='hammer' and OPEN is None:OPEN=BLOW
# Cloth is simulated at 25 steps a second, whatever the number of pictures: finer steps make every contact kick harder (measured 29 December 2026: hem 38 cm up with 100 steps, 25 with 44)
NS=max(16,KEEP)   # the cloth is worked out at the very moments the pictures show
NS=int(NS);END=PRE+NS*LOOPS+1
restp=({b.name:b.matrix_local.to_quaternion() for b in rig.data.bones},bone('Hips').head_local.copy())
def lerp(a,b,u):return ({k:a[0][k].slerp(b[0].get(k,a[0][k]),u) for k in a[0]},a[1].lerp(b[1],u))
def moment(x):
 """the pose at any point of the loop, x in poses"""
 a=int(x)%N;return lerp(L[a],L[(a+1)%N],x-int(x))
for f in range(1,END+1):
 if f<=PRE:u=(f-1)/PRE;u=u*u*(3-2*u);pz=lerp(restp,L[0],u)
 else:pz=moment(((f-PRE-1)%NS)*N/NS)
 apply(rig,pz,f)
s.frame_start=1;s.frame_end=END
# ---------- dressing ----------
for m in [m for m in skin.modifiers]:pass
hit=skin.copy();hit.data=skin.data.copy();hit.name='Hit';s.collection.objects.link(hit)
bm=bmesh.new();bm.from_mesh(hit.data);dl_=bm.verts.layers.deform.active;hg=[hit.vertex_groups[k].index for k in((('LeftForeArm','RightForeArm') if WEAR.get('tunic',{}).get('sleeve',.2)<.30 or OUT=='hammer' else ())+('LeftHand','RightHand','LThumb','RThumb','LeftFingerBase','RightFingerBase','LeftHandFinger1','RightHandFinger1')) if k in hit.vertex_groups]
bmesh.ops.delete(bm,geom=[v for v in bm.verts if sum(v[dl_].get(i,0) for i in hg)>.3],context='VERTS');bm.to_mesh(hit.data);bm.free();hit.hide_render=True
if not SOL:                                                # wool never shows ribs and chest muscles: hollows of the trunk are filled before the cloth is laid on
 bm=bmesh.new();bm.from_mesh(hit.data);bm.normal_update();from mathutils.bvhtree import BVHTree as BT_
 bv_=BT_.FromBMesh(bm);tr=[v for v in bm.verts if .92*Z<v.co.z<sh_top_(arm) and abs(v.co.x)<.185*W and not v.is_boundary]
 for _ in range(60):bmesh.ops.smooth_vert(bm,verts=tr,factor=.5,use_axis_x=True,use_axis_y=True,use_axis_z=False)
 for _ in range(3):
  for v in tr:
   q_,n_,_i,_d=bv_.find_nearest(v.co)
   if q_ is not None and (v.co-q_).dot(n_)<0:v.co=q_.copy()
  bmesh.ops.smooth_vert(bm,verts=tr,factor=.35,use_axis_x=True,use_axis_y=True,use_axis_z=True)
 bm.to_mesh(hit.data);bm.free()
RCUT=OUT in WEAR.get('cape',{}).get('round_for',[])
LONGSKIRT=(WEAR.get('tunic',{}).get('hem',.5)<.30 or OUT in WEAR.get('tunic',{}).get('petticoat',[])) and 'still' not in A and not SOL
if LONGSKIRT:                                              # a petticoat: one smooth form round both legs at every moment, so a long hem slides and never wraps round a lifted heel
 pe=np.empty(len(hit.data.vertices)*3,'f4');hit.data.vertices.foreach_get('co',pe);low_=pe.reshape(-1,3)[:,2]<.90*Z;LV,KD=16,40;zt=.86*Z;dirs=np.array([(cos(i/KD*2*pi),sin(i/KD*2*pi)) for i in range(KD)]);dot_=dirs@dirs.T;shapes=[]
 for f in range(1,PRE+NS+1):
  s.frame_set(f);e_=hit.evaluated_get(C.evaluated_depsgraph_get());q_=np.empty(len(e_.data.vertices)*3,'f4');e_.data.vertices.foreach_get('co',q_);q_=q_.reshape(-1,3)[low_];ce=[];ra=[]
  for j in range(LV):
   z_=.01+(zt-.01)*j/(LV-1);b_=q_[(q_[:,2]>z_-.05)&(q_[:,2]<z_+.05+.26*(1-j/(LV-1)))][:,:2]          # what is higher up counts for the lower part too: the form never narrows under a raised foot
   c_=(b_.min(0)+b_.max(0))/2;h_=((b_-c_)@dirs.T).max(0)+.010;r_=np.where(dot_>.12,h_[None,:]/np.maximum(dot_,.12),9.).min(1);ce.append(c_);ra.append(r_)
  ce=np.array(ce);ra=np.array(ra)
  for _ in range(3):
   ce[1:-1]=(ce[:-2]+2*ce[1:-1]+ce[2:])/4;ra[1:-1]=(ra[:-2]+2*ra[1:-1]+ra[2:])/4;ra=(np.roll(ra,1,1)+2*ra+np.roll(ra,-1,1))/4
  shapes.append(np.concatenate([np.c_[ce[j]+dirs*ra[j][:,None],np.full(KD,.01+(zt-.01)*j/(LV-1))] for j in range(LV)]))
 pet=mesh_obj('Petticoat',[tuple(map(float,v)) for v in shapes[0]],[(j*KD+k,j*KD+(k+1)%KD,(j+1)*KD+(k+1)%KD,(j+1)*KD+k) for j in range(LV-1) for k in range(KD)]);pet.hide_render=True
 for sh_ in shapes:pet.shape_key_add(name='m',from_mix=False).data.foreach_set('co',sh_.astype('f4').ravel())
 K_=pet.data.shape_keys;K_.use_relative=False;fr_=[k.frame for k in K_.key_blocks]
 for f in range(1,END+1):K_.eval_time=fr_[f-1 if f<=PRE else PRE+(f-PRE-1)%NS];K_.keyframe_insert('eval_time',frame=f)
 bm=bmesh.new();bm.from_mesh(hit.data);bmesh.ops.delete(bm,geom=[v for v in bm.verts if v.co.z<.78*Z and abs(v.co.x)<.3*W],context='VERTS');bm.to_mesh(hit.data);bm.free();collide(pet);s.frame_set(1);print('SAY petticoat',len(shapes),'moments, widest',round(float(max(x[:,1].max()-x[:,1].min() for x in shapes)),2))
collide(hit)
if 'slip' in WEAR.get('tunic',{}) and OUT in('strike','shoot','hammer'):
 for o in [hit]+([pet] if LONGSKIRT else []):o.collision.cloth_friction=WEAR['tunic']['slip'];o.collision.damping=.2
for o in [skin]+[o for o in bpy.data.objects if o.type=='MESH' and o.name.startswith('Human.')]:
 if 'rest' not in o.data.attributes:rest(o)   # where each point sits on the standing figure: the painter's map
belt=1.045*Z;sh=arm.head_local.z
near=lambda x,w:max(0,1-abs(x)/w)
SOFT=[]
BRAIES=None
if WEAR.get('braies') and 'still' not in A:                 # linen under-trousers to the knee: nobody is half naked when a fight throws the tunic up
 def leg_room(z_):
  u_=max(0,min(1,(z_-.50*Z)/(.50*Z)));return .009+.027*sin(pi*min(1,.12+u_*1.05))**.8*(1-u_)**.6
 BRAIES=skin.copy();BRAIES.data=skin.data.copy();BRAIES.name='Braies';s.collection.objects.link(BRAIES);bm=bmesh.new();bm.from_mesh(BRAIES.data)
 for z_,no_ in((.545*Z,-1),(1.05*Z,1)):bmesh.ops.bisect_plane(bm,geom=bm.verts[:]+bm.edges[:]+bm.faces[:],plane_co=(0,0,z_),plane_no=(0,0,no_),clear_outer=True)
 bmesh.ops.delete(bm,geom=[v for v in bm.verts if abs(v.co.x)>.33*W],context='VERTS');bm.normal_update();mv_=[(v,v.normal*(leg_room(v.co.z)+.006*sin(v.co.z*44+v.co.x*30)*sin(v.co.y*26+v.co.z*9)+.004*sin(v.co.z*23-v.co.x*50))) for v in bm.verts]
 for v,m_ in mv_:v.co+=m_
 bm.to_mesh(BRAIES.data);bm.free();BRAIES.data.materials.clear();BRAIES.data.materials.append(material('braies','linen',(.40,.34,.25),6,sat=.4,val=.95));[setattr(p_,'use_smooth',True) for p_ in BRAIES.data.polygons];so_=BRAIES.modifiers.new('t','SOLIDIFY');so_.thickness=.004;so_.offset=1
 hn_=[v.normal.copy() for v in hit.data.vertices]           # what the tunic lies on now has the trousers on
 for v,n_ in zip(hit.data.vertices,hn_):
  if .50*Z<v.co.z<1.02*Z and abs(v.co.x)<.33*W:v.co+=n_*(leg_room(v.co.z)+.010)
if OUT in('die','take'):                                             # who falls, falls on something
 fl_=mesh_obj('Floor',[(-4,-4,-.004),(4,-4,-.004),(4,4,-.004),(-4,4,-.004)],[(0,1,2,3)]);fl_.hide_render=True;collide(fl_,.006)
def fabric(n,d,scale=5):return material(n,d.get('cloth','linen'),d.get('color',(.5,.3,.2)),scale,sat=d.get('sat',.6),val=d.get('val',1.25),bump=.9)
def paint(o,mat_,where,color):
 """a second colour on the same cloth: hem band, apron. No extra layer to simulate"""
 a_=o.data.attributes.new('trim','FLOAT','POINT');a_.data.foreach_set('value',[where(v.co) for v in o.data.vertices])
 t=mat_.node_tree;bs=t.nodes['Principled BSDF'];old=bs.inputs[0].links[0].from_socket;at=t.nodes.new('ShaderNodeAttribute');at.attribute_name='trim';mr=t.nodes.new('ShaderNodeMapRange');mr.inputs[1].default_value=.4;mr.inputs[2].default_value=.6
 gr=t.nodes.new('ShaderNodeRGBToBW');mx=t.nodes.new('ShaderNodeMixRGB');mu=t.nodes.new('ShaderNodeMixRGB');mu.name='TRIM';mu.blend_type='MULTIPLY';mu.inputs[0].default_value=1;mu.inputs[2].default_value=(*color,1);ov=t.nodes.new('ShaderNodeMapRange');ov.inputs[1].default_value=0;ov.inputs[2].default_value=.45;ov.inputs[3].default_value=.55;ov.inputs[4].default_value=1.15
 L_=t.links.new;L_(at.outputs['Fac'],mr.inputs[0]);L_(old,gr.inputs[0]);L_(gr.outputs[0],ov.inputs[0]);L_(ov.outputs[0],mu.inputs[1]);L_(mr.outputs[0],mx.inputs[0]);L_(old,mx.inputs[1]);L_(mu.outputs[0],mx.inputs[2]);L_(mx.outputs[0],bs.inputs[0])
if not SOL:
 T_=WEAR['tunic'];hem_=T_.get('hem',.50)*Z
 tun=shell('Tunic',T_.get('loose',.022),hem_,T_.get('sleeve',.21)*W,T_.get('flare',.055),cuff=T_.get('cuff',.014));skinned(tun);mt=fabric('tunic',T_);tun.data.materials.append(mt)
 if T_.get('apron'):
  paint(tun,mt,lambda c:max(0,min(1,.5+min((.125*W-abs(c.x))/.03,(belt+.0-c.z)/.03,(c.z-hem_-.10*Z)/.03,(-c.y)/.03)*.5)),T_['apron'])
 elif T_.get('band'):paint(tun,mt,lambda c:max(0,min(1,.5+(hem_+.055*Z-c.z)/.03*.5)),T_['band'])
 for v in tun.data.vertices:
  if abs(v.co.x)<.235*W:
   k_=max(0,1-abs(v.co.z-belt)/(.075*Z));k_=k_*k_*(3-2*k_)*T_.get('cinch',.13);v.co.x*=1-k_;v.co.y*=1-k_
 if 'cape' in WEAR:                                       # what the cape lies on: the tunic without its sleeves, so no arm can catch it
  back=tun.copy();back.data=tun.data.copy();back.name='Backrest';s.collection.objects.link(back);bm=bmesh.new();bm.from_mesh(back.data);bm.normal_update()
  for v in bm.verts:v.co+=v.normal*.010
  bmesh.ops.delete(bm,geom=[v for v in bm.verts if v.co.z>belt and abs(v.co.x)>.185*W],context='VERTS');bm.to_mesh(back.data);bm.free();back.hide_render=True
 cloth(tun,lambda c:max(near(c.z-belt,.022)*1.4,1 if c.z>sh+.035*W and abs(c.x)<.16*W else 0,(T_.get('sleeve_hold',{}).get(OUT,.62) if abs(c.x)>.17*W else .5) if c.z>belt+.03*Z else 0),shrink=T_.get('shrink',-.07),bend=T_.get('stiff',.15),mass=T_.get('mass',.22));SOFT=[tun]
 if T_.get('air',0):                                       # like a petticoat: keeps the skirt from being drawn in between the legs
  c_=tun.modifiers['cloth'].settings;pg=tun.vertex_groups.new(name='air')
  for v in tun.data.vertices:
   a_=max(0,min(1,(belt-.10*Z-v.co.z)/(.18*Z)))
   if a_>0:pg.add([v.index],a_,'REPLACE')
  c_.use_pressure=True;c_.uniform_pressure_force=T_['air'];c_.pressure_factor=1;c_.vertex_group_pressure='air'
else:
 tun=shell('Tunic',.014,.52*Z,.24,.045);skinned(tun);tun.data.materials.append(material('tunic','wool',(1.0,.16,.12),7,sat=.35,val=1.5))
 cloth(tun,lambda c:max(1 if .98*Z<c.z<1.30*Z else 0,1 if c.z>sh+.02 and abs(c.x)<.16 else 0),shrink=-.04,bend=.2,mass=.25)
 mail=shell('Mail',.030,.70*Z,.155,.030);skinned(mail);mail.data.materials.append(material('mail','mail',(1.0,1.0,1.06),9,metal=.85,rough=.38,bump=1.4,val=1.7))
 cloth(mail,lambda c:max(near(c.z-belt,.03)*1.4,1 if c.z>sh-.01 and abs(c.x)<.17 else 0),mass=.9,stiff=25,bend=.6,dist=.010,shrink=-.02);SOFT=[tun,mail]
 # cloak: a wool sheet fixed at the shoulders
 nx,nz=26,46;V=[];F=[]
 for r in range(nz):
  v=r/(nz-1);z=(sh+.075)-v*.86
  for c in range(nx):
   u=c/(nx-1)*2-1;w=.205+v*.20;fold=.018*cos(c*1.45)*min(1,v*3)
   V.append((u*w,.105+.075*v+fold-.075*abs(u)**2.2*(1-v*.5)+(.02 if v<.02 else 0),z-.030*abs(u)**2*(1-v)))
 for r in range(nz-1):
  for c in range(nx-1):F.append((r*nx+c,r*nx+c+1,(r+1)*nx+c+1,(r+1)*nx+c))
 from mathutils.bvhtree import BVHTree
 bt=BVHTree.FromPolygons([v.co for v in mail.data.vertices],[list(p.vertices) for p in mail.data.polygons]);prev=[-9]*nx
 for i,(x,y,z) in enumerate(V):
  h=bt.ray_cast(Vector((max(-.24,min(.24,x)),1,min(z,sh+.055))),Vector((0,-1,0)));c=i%nx;yy=(h[0].y if h[0] else -.02)+.024+.016*cos(c*1.45)*min(1,(i//nx)/12);yy=max(yy,prev[c]);prev[c]=yy;V[i]=(x,yy,z)
 cape=mesh_obj('Cloak',V,F);[setattr(p,'use_smooth',True) for p in cape.data.polygons];rest(cape);cape.data.materials.append(material('cloak','wool',(.92,.10,.075),5,sat=.35,val=1.35))
 for b in('Spine1',):cape.vertex_groups.new(name=b).add(range(len(V)),1,'REPLACE')
 am=cape.modifiers.new('rig','ARMATURE');am.object=rig;zt=sh+.075
 collide(mail,.008);cloth(cape,lambda c:1 if c.z>zt-.062 else 0,mass=.32,bend=.5,dist=.012,friction=10);SOFT.append(cape)
# ---------- hard pieces (follow bones) ----------
HARD=[BRAIES] if BRAIES else []
def lathe(n,prof,m,R=40,skip=None,ex=1.12,fold=None):
 V=[];F=[]
 for r,(z,w) in enumerate(prof):
  for k in range(R):t=k/R*2*pi;w_=w+(fold(z,t) if fold else 0);V.append((hc.x+cos(t)*w_,hc.y+sin(t)*w_*ex,z))
 for r in range(len(prof)-1):
  for k in range(R):
   if skip and skip((prof[r][0]+prof[r+1][0])/2,(k+.5)/R*2*pi):continue
   F.append((r*R+k,r*R+(k+1)%R,(r+1)*R+(k+1)%R,(r+1)*R+k))
 o=mesh_obj(n,V,F);bm=bmesh.new();bm.from_mesh(o.data);bmesh.ops.delete(bm,geom=[v for v in bm.verts if not v.link_faces],context='VERTS');bmesh.ops.remove_doubles(bm,verts=bm.verts,dist=.0015);bmesh.ops.recalc_face_normals(bm,faces=bm.faces);bm.to_mesh(o.data);bm.free()
 for p in o.data.polygons:p.use_smooth=True
 rest(o);o.data.materials.append(m);return o
hd=bone('Head');hv=[v.co for v in skin.data.vertices if v.co.z>hd.head_local.z+.03*W];hc=Vector(((min(v.x for v in hv)+max(v.x for v in hv))/2,(min(v.y for v in hv)+max(v.y for v in hv))/2,0));htop=max(v.z for v in hv);hy=(max(v.y for v in hv)-min(v.y for v in hv))/2;hx=(max(v.x for v in hv)-min(v.x for v in hv))/2
for kind in('veil','hood'):
 if kind not in WEAR:continue
 K_=WEAR[kind];w=max(hx,hy/1.12)+.011;chin=htop-.215*W;bot=sh-K_.get('length',.10)*W;brow=htop-K_.get('brow',.055)*W;P_=[]
 for r in range(9):a_=r/8*pi/2;P_.append((htop+.012-(1-cos(a_))*(.115*W+.012),max(.002,w*sin(a_))))
 z=P_[-1][0]
 for r in range(1,15):
  u=r/14;zz=z+(bot-z)*u;sp=max(0,(sh+.09*W-zz)/(sh+.09*W-bot)) if zz<sh+.09*W else 0;P_.append((zz,w*(1-.10*min(1,u*3)*(kind=='hood'))+((.200 if kind=='hood' else .210)*W+.016-w)*min(1,sp*1.45)))
 gap=radians(K_.get('face',50))
 face=(lambda z_,t:z_<brow and abs(((t+pi/2+pi)%(2*pi))-pi)<gap and (kind=='veil' or z_>chin))
 vl=lathe(kind,P_,fabric(kind,K_,4),60,face,fold=lambda z_,t:(.0035*sin(t*5+z_*60)+.003*sin(t*3-z_*95)+max(0,min(1,(brow-z_)/(.2*W)))*.010*cos(t*11))*(1 if z_<htop-.01 else 0));skinned(vl);gh=vl.vertex_groups['Head']
 for v in vl.data.vertices:
  t_=max(0,min(1,(v.co.z-(chin-.085*W))/(.075*W)))
  if t_>0:
   for g_ in list(v.groups):vl.vertex_groups[g_.group].add([v.index],g_.weight*(1-t_),'REPLACE')
   gh.add([v.index],t_,'REPLACE')
 collide(tun,.006);cloth(vl,lambda c:1 if c.z>chin+.045*W else (max(.28,.62-(chin-c.z)*2.2) if kind=='hood' else max(0,.52-(chin-c.z)*3.6)),mass=.22,bend=.3,dist=.008,friction=10,shrink=-.02);SOFT.append(vl)
if 'cape' in WEAR:
 K_=WEAR['cape'];nx,nz=64,44;PL=K_.get('pleats',4.4);V=[];F=[];Ln=K_.get('length',.86)*Z;top_=sh+.060*W;tv=[v.co.copy() for v in tun.data.vertices]
 for r in range(nz):
  v=r/(nz-1)
  for c in range(nx):
   u=c/(nx-1)*2-1;x=u*(.262+v*.300)*W+.012*W*sin(u*PL*pi*2)*min(1,v*3);V.append((x,(.150+.06*v)*W-.10*W*abs(u)**2.2*(1-v*.6)+.030*cos(u*PL*pi)*min(1,v*4),top_-v*Ln-.030*abs(u)**2*(1-v)))
 for r in range(nz-1):
  for c in range(nx-1):F.append((r*nx+c,r*nx+c+1,(r+1)*nx+c+1,(r+1)*nx+c))
 from mathutils.bvhtree import BVHTree
 bt=BVHTree.FromPolygons(tv,[list(p.vertices) for p in tun.data.polygons]);prev=[-9]*nx
 for i,(x,y,z) in enumerate(V):
  h=bt.ray_cast(Vector((max(-.22*W,min(.22*W,x)),1,min(z,sh+.045*W))),Vector((0,-1,0)));c=i%nx;yb_=(h[0].y if h[0] else -.02)+.020;yb_=max(yb_,prev[c]);prev[c]=yb_;yy=yb_+(.046+.022*sin((c/(nx-1))*7.3+1.1))*(1+cos(((c/(nx-1)*2-1)+.055*sin((c/(nx-1))*9.1+.4)+.03*sin((c/(nx-1))*17.7))*PL*pi))*min(1,(i//nx)/14);V[i]=(x,yy,z)
 ROUND=RCUT                                              # worn round the shoulders on the road, thrown back in a fight
 if ROUND:                                                # a real cloak: part of a circle, laid like a tent over shoulders and stretched arms; it falls into its folds by itself
  nx,nz=96,50;V=[];FLAT=[];sl=abs(ad.z)/max(.2,abs(ad.x));half=radians(K_.get('round',125));sk_=K_.get('skew',.13);Ln=K_.get('round_length',1.28)*Z
  for r in range(nz):
   for c in range(nx):
    u=c/(nx-1)*2-1;v=r/(nz-1);FLAT.append((u*(.262+v*.300)*W,.15*W,top_-v*K_.get('flat',1.06)*Z-.030*abs(u)**2*(1-v)));th=u*half;r0=.098*W;s_=Ln*(1+sk_*sin(th))*(r/(nz-1));x_=r0+s_*cos(math_atan(sl*.93));ex=max(0,x_-.19*W);z_=sh+.092*W-sl*.93*ex-(.10*W*max(0,x_-r0)/(.19*W-r0)*.12 if x_<.19*W else .012*W);V.append((sin(th)*x_,.018*W+cos(th)*x_*(.90 if abs(th)<pi/2 else .72),z_))
  F=[(r*nx+c,r*nx+c+1,(r+1)*nx+c+1,(r+1)*nx+c) for r in range(nz-1) for c in range(nx-1)]
 # FLAT: the painter's map stays that of the flat sheet, weave and border follow the cloth
 cp=mesh_obj('Cape',V,F);[setattr(p,'use_smooth',True) for p in cp.data.polygons];rest(cp);ROUND and cp.data.attributes['rest'].data.foreach_set('vector',[x_ for p_ in FLAT for x_ in p_]);cp.data.materials.append(fabric('cape',K_,5));cp.vertex_groups.new(name='Spine1').add(range(len(V)),1,'REPLACE');am=cp.modifiers.new('rig','ARMATURE');am.object=rig
 if 'hit' not in tun.modifiers:collide(tun,.006)
 collide(back,.008)
 cloth(cp,(lambda c:max(0,min(1,(.205*W-(c.x*c.x+(c.y-.018*W)**2)**.5)/(.05*W)))) if ROUND else lambda c:1 if c.z>top_-.055*W else (max(.17,.74-(top_-c.z)*1.3) if OUT in('strike','shoot') else max(0,.72-(top_-c.z)*2.6)),mass=.40,bend=.22,dist=.010,friction=10);SOFT.append(cp)
 if K_.get('fur'):
  random.seed(4);V=[];F=[]
  for i in range(2600):
   t=radians(random.uniform(-25,205));rr=random.uniform(.105,.205)*W;p=Vector((cos(t)*rr*1.12,.035+sin(t)*rr*.72,sh+(.098-.045*((rr/W-.105)/.10)**1.5+.012)*W));d=Vector((cos(t)*.8+random.gauss(0,.3),sin(t)*.8+random.gauss(0,.3),random.uniform(-.2,.7))).normalized()*random.uniform(.030,.055);q_=Vector((-sin(t),cos(t),0))*.0035;b_=len(V);V+=[p-q_,p+q_,p+d];F.append((b_,b_+1,b_+2))
  fu=mesh_obj('Fur',V,F);fu.data.materials.append(flat('fur',K_['fur'],.9));HARD.append(rigid(fu,'Spine1'))
if 'hat' in WEAR:
 K_=WEAR['hat'];b_=htop-.075*W;w=max(hx,hy/1.12)+.012;br=K_.get('brim',.15)
 ht=lathe('Hat',[(htop+.052,.004),(htop+.046,w*.45),(htop+.020,w*.82),(b_+.02,w*1.02),(b_,w*1.06),(b_-.012,w+br*.5),(b_-.030,w+br)],material('straw','sack',K_.get('color',(1.0,.72,.34)),4,sat=.9,val=1.5),40);K3=Matrix.Translation(Vector((hc.x,hc.y,b_)))@Matrix.Rotation(radians(-K_.get('back',16)),4,'X')@Matrix.Translation(-Vector((hc.x,hc.y,b_-.012)));random.seed(6)
 for v in ht.data.vertices:
  r_=(Vector((v.co.x-hc.x,v.co.y-hc.y))).length;t_=atan2(v.co.y-hc.y,v.co.x-hc.x);v.co.z+=max(0,r_-w*1.1)/max(.01,br)*(.012*sin(2*t_+.6)+.007*sin(3*t_));v.co=K3@v.co
 so=ht.modifiers.new('t','SOLIDIFY');so.thickness=.007;HARD.append(rigid(ht,'Head'))
if 'helmet' in WEAR:
 b_=htop-.066*W;w=max(hx,hy/1.12)+.014;hm=lathe('Helm',[(htop+.085,.003),(htop+.055,w*.32),(htop+.012,w*.72),(htop-.04,w*.96),(b_,w*1.02),(b_-.022,w*1.04)],IRON,40);so=hm.modifiers.new('t','SOLIDIFY');so.thickness=.005;HARD.append(rigid(hm,'Head'))
 rm=lathe('Rim',[(b_+.004,w*1.07),(b_-.026,w*1.08)],BRASS,40);so=rm.modifiers.new('t','SOLIDIFY');so.thickness=.006;HARD.append(rigid(rm,'Head'))
 ns=mesh_obj('Nasal',[(hc.x+x_,hc.y-w*1.12*1.10,z_) for x_,z_ in((-.014,b_),(.014,b_),(.011,b_-.075),(-.011,b_-.075))],[(0,1,2,3)]);rest(ns);ns.data.materials.append(IRON);so=ns.modifiers.new('t','SOLIDIFY');so.thickness=.006;HARD.append(rigid(ns,'Head'))
if 'beard' in WEAR:
 random.seed(3);V=[];F=[];ch=min((v for v in hv if v.z<htop-.17*W),key=lambda v:v.y,default=hv[0]);L_=WEAR['beard'].get('length',.07)
 # jaw and chin up to a ragged line below the cheeks, the lips stay free, a short moustache above them
 mid=[v.co for v in skin.data.vertices if abs(v.co.x-hc.x)<.007*W and v.co.y<hc.y and htop-.27*W<v.co.z<htop-.05*W];nose=min(mid,key=lambda c:c.y).z
 lip=nose-.038*W;print('SAY mouth',round((htop-lip)/W,3),'nose',round((htop-nose)/W,3));fv=[]
 for v in skin.data.vertices:
  z=v.co.z;x=abs(v.co.x-hc.x)
  if not(lip-.062*W<z<lip+.045*W and v.co.y<hc.y+.012 and x<hx):continue
  line=lip-.014*W if x<.030*W else lip-.004*W+min(.052*W,(x-.030*W)*1.15)
  if z<line:fv.append((v,min(1,.25+(line-z)/(.030*W)),0))
  elif x<.031*W and lip+.008*W<z<lip+.020*W and v.co.y<hc.y-.05*W:fv.append((v,.30,1))
 locks=[]
 for v,g_,mo in random.sample(fv,min(len(fv),110)):
  if not mo:locks.append((v.co.copy(),(v.normal*.40+Vector((random.gauss(0,.20),-.10+random.gauss(0,.10),-1))).normalized(),L_*g_*random.uniform(.40,1.25)))
 for i in range(8000):
  v,g_,mo=random.choice(fv)
  if random.random()>.25+g_:continue
  p=v.co+Vector([random.gauss(0,.0035) for _ in range(3)]);w_=random.uniform(.0006,.0010);b_=len(V)
  if mo:sx=1 if v.co.x>hc.x else -1;d=(Vector((sx*.75,-.10,-.62))+v.normal*.25+Vector((random.gauss(0,.12),0,random.gauss(0,.1)))).normalized();ln=random.uniform(.010,.019);tip=p+d*ln
  else:lk=min(random.sample(locks,24),key=lambda l:(l[0]-p).length);d=(lk[1]*.8+v.normal*.22+Vector((random.gauss(0,.07),random.gauss(0,.05),0))).normalized();ln=L_*g_*random.uniform(.30,1.05);tip=lk[0]+lk[1]*lk[2]
  pts=[p,p+d*ln*.4+v.normal*ln*.08,(p+d*ln*.75).lerp(tip,.0 if mo else .25),(p+d*ln).lerp(tip,0 if mo else .28)]
  side_=d.cross(v.normal);side_=(side_.normalized() if side_.length>.05 else Vector((1,0,0))).lerp(Vector((random.gauss(0,1),random.gauss(0,1),0)).normalized(),.25)
  for k_,q_ in enumerate(pts):t_=side_*w_*(1.3,1.2,.9,.25)[k_];V+=[q_-t_,q_+t_]
  for k_ in range(3):F.append((b_+2*k_,b_+2*k_+1,b_+2*k_+3,b_+2*k_+2))
 be=mesh_obj('Beard',V,F);bc_=WEAR['beard'].get('color',(.10,.05,.025));[be.data.materials.append(flat('beard',tuple(c_*k_ for c_ in bc_),.8)) for k_ in(1,.72,.42)];rg_=random.Random(7);pk_=[rg_.choices((0,1,2),(6,3,2))[0] for _ in range(len(F)//3+1)];[setattr(p_,'material_index',pk_[p_.index//3]) for p_ in be.data.polygons];HARD.append(rigid(be,'Head'))

def shoes(top,m,inf=.006):
 obs=[]
 for sg in(-1,1):
  vs=[v.co.copy() for v in skin.data.vertices if v.co.z<top and v.co.x*sg>0];ank=bone('LeftFoot').head_local.y
  for part in([c for c in vs if c.z<.085*Z],[c for c in vs if c.z>.03*Z and c.y>ank-.075]):
   bm=bmesh.new();[bm.verts.new(c) for c in part];h=bmesh.ops.convex_hull(bm,input=bm.verts[:]);bmesh.ops.delete(bm,geom=list({g for g in h['geom_interior']+h['geom_unused'] if isinstance(g,bmesh.types.BMVert)}),context='VERTS');bmesh.ops.recalc_face_normals(bm,faces=bm.faces);bm.normal_update()
   for v in bm.verts:v.co+=v.normal*inf
   me=bpy.data.meshes.new('b');bm.to_mesh(me);bm.free();o=bpy.data.objects.new('Boots',me);s.collection.objects.link(o);obs.append(o)
 bpy.ops.object.select_all(action='DESELECT');[o.select_set(True) for o in obs];C.view_layer.objects.active=obs[0];bpy.ops.object.join();o=obs[0];o.data.remesh_voxel_size=.008;bpy.ops.object.voxel_remesh();bm=bmesh.new();bm.from_mesh(o.data)
 for _ in range(5):bmesh.ops.smooth_vert(bm,verts=bm.verts,factor=.5,use_axis_x=True,use_axis_y=True,use_axis_z=True)
 bmesh.ops.bisect_plane(bm,geom=bm.verts[:]+bm.edges[:]+bm.faces[:],plane_co=(0,0,top-.012),plane_no=(0,0,1),clear_outer=True);bm.to_mesh(o.data);bm.free();o.data.materials.clear();o.data.materials.append(m)
 for p in o.data.polygons:p.use_smooth=True
 rest(o);skinned(o);so=o.modifiers.new('t','SOLIDIFY');so.thickness=.005;return o
HARD.append(shoes(WEAR.get('boots',.20 if hem_>.3*Z else .11)*Z if not SOL else .20*Z,LEATHER))
def soles():
 bo_=next(o for o in HARD if o.name.startswith('Boots'));obs=[]
 for sg in(-1,1):
  z0_=min(v.co.z for v in bo_.data.vertices);pts=[v.co.xy.copy() for v in bo_.data.vertices if v.co.z<z0_+.024*Z and v.co.x*sg>0]
  bm=bmesh.new();[bm.verts.new((p.x,p.y,0)) for p in pts];h=bmesh.ops.convex_hull(bm,input=bm.verts[:]);ring=[v.co.xy.copy() for v in bm.verts if v.link_faces or v.link_edges];bm.free()
  c=sum(ring,Vector((0,0)))/len(ring);R=36;out_=[];NS=[Vector((cos(a_/48*2*pi),sin(a_/48*2*pi))) for a_ in range(48)]
  for k in range(R):
   d=Vector((cos(k/R*2*pi),sin(k/R*2*pi)));far=min((max((p-c).dot(n_) for p in ring)/n_.dot(d) for n_ in NS if n_.dot(d)>.15));out_.append(d*far)
  sm=[(out_[k-1]+out_[k]*2+out_[(k+1)%R])/4 for k in range(R)];V=[];F=[]
  for z_,g_ in((-.004,.95),(.000,1.0),(.010*Z,1.012),(.0125*Z,.96)):V+=[(c.x+p.x*g_,c.y+p.y*g_,z_+z0_) for p in sm]
  for r in range(3):F+=[(r*R+k,r*R+(k+1)%R,(r+1)*R+(k+1)%R,(r+1)*R+k) for k in range(R)]
  F+=[tuple(range(R))[::-1]];obs.append(mesh_obj('Sole',V,F))
 bpy.ops.object.select_all(action='DESELECT');[o.select_set(True) for o in obs];C.view_layer.objects.active=obs[0];bpy.ops.object.join();o=obs[0];rest(o);o.data.materials.append(flat('sole',(.055,.032,.018),.85));skinned(o);return o
HARD.append(soles())
def beltring(z,h,off,m,src):
 """leather belt that follows the pinned waist line"""
 co=[v.co.copy() for v in src.data.vertices if abs(v.co.z-z)<.02 and abs(v.co.x)<(.3 if SOL else .235*W)];R=40;rad=[0]*R
 for k in range(R):
  t=k/R*2*pi;d=Vector((cos(t),sin(t),0));rad[k]=max([c.x*d.x+c.y*d.y for c in co if Vector((c.x,c.y,0)).normalized().dot(d)>(.95 if SOL else .985)] or [.17*W])+off
 nr=8 if h>.05 and not SOL else 2;V=[];F=[]
 for j in range(nr):
  v_=j/(nr-1);wr=0 if nr==2 else .0030*sin(v_*9.5+.5)+.0022*sin(v_*17+1)
  for k in range(R):f_=k/R*2*pi;r_=rad[k]+wr+(0 if nr==2 else .0018*sin(f_*3+v_*6)+.0012*sin(f_*7-v_*9));V.append((cos(f_)*r_,sin(f_)*r_,z-h/2+h*v_+(0 if nr==2 else .004*sin(f_*2+1))))
 for j in range(nr-1):F+=[(j*R+k,j*R+(k+1)%R,(j+1)*R+(k+1)%R,(j+1)*R+k) for k in range(R)]
 o=mesh_obj('Belt',V,F);[setattr(p,'use_smooth',True) for p in o.data.polygons];rest(o);o.data.materials.append(m);so=o.modifiers.new('t','SOLIDIFY');so.thickness=.008 if nr==2 else .003;so.offset=1;skinned(o);o.modifiers.move(1,0);return o,rad
BL=WEAR.get('belt',{'kind':'leather','buckle':'brass'});BK=BL.get('kind','leather');bo,rad=beltring(belt,.045 if SOL else {'leather':.032,'sash':.055,'cord':.016}[BK],.004,LEATHER if BK=='leather' else flat('beltcloth',tuple(BL.get('color',(.30,.22,.14))),.9),tun);HARD.append(bo)
def prim(k,m,**a):
 getattr(bpy.ops.mesh,'primitive_'+k+'_add')(**a);o=C.object;o.data.materials.append(m)
 for p in o.data.polygons:p.use_smooth=True
 bpy.ops.object.transform_apply(location=False,rotation=True,scale=True) if False else None
 rest(o);return o
hd=bone('Head');hv=[v.co for v in skin.data.vertices if v.co.z>hd.head_local.z+.03];hc=Vector(((min(v.x for v in hv)+max(v.x for v in hv))/2,(min(v.y for v in hv)+max(v.y for v in hv))/2,0));htop=max(v.z for v in hv);hy=(max(v.y for v in hv)-min(v.y for v in hv))/2;hx=(max(v.x for v in hv)-min(v.x for v in hv))/2
if 'quiver' in WEAR:
 # the strap that holds it: over the right shoulder, under the left arm
 from mathutils.bvhtree import BVHTree
 TR=BVHTree.FromPolygons([v.co for v in tun.data.vertices],[tuple(p_.vertices) for p_ in tun.data.polygons]);pa,pb=Vector((-.105*W,.0,sh+.05*W)),Vector((.165*W,.0,belt+.13*Z));cs=(pa+pb)/2;ex_=(pb-pa).normalized();ey_=Vector((0,1,0));en_=ex_.cross(ey_);V=[];F=[];R=56
 for k in range(R):
  f_=k/R*2*pi;d_=ex_*cos(f_)+ey_*sin(f_)
  for w_ in(-.017,.017):
   h_=TR.ray_cast(cs+en_*w_+d_*.6,-d_,.6);V.append((h_[0]+h_[1]*.006) if h_[0] is not None else cs+en_*w_+d_*.17)
 F=[(2*k,2*((k+1)%R),2*((k+1)%R)+1,2*k+1) for k in range(R)];sp_=mesh_obj('Strap',V,F);[setattr(p_,'use_smooth',True) for p_ in sp_.data.polygons];rest(sp_);sp_.data.materials.append(flat('strap',(.13,.06,.028),.75));skinned(sp_);so=sp_.modifiers.new('t','SOLIDIFY');so.thickness=.004;so.offset=1;HARD.append(sp_)
 qv=[];LQ=material('quiver','leather',(.40,.23,.12),6,val=.85,bump=1.3);b0=prim('cone',LQ,radius1=.045,radius2=.062,depth=.52,vertices=28,end_fill_type='NOTHING');b0.data.transform(Matrix.Diagonal((1.,.88,1,1)));ST_=flat('stitch',(.42,.33,.20),.9);[qv.append(prim('cube',ST_,size=1,location=(.0535+.032*(z_/13-.5),(.006 if z_%2 else -.006),-.235+z_*.0355),scale=(.004,.010,.0035))) for z_ in range(14)];b0.modifiers.new('t','SOLIDIFY').thickness=.006;qv.append(b0)
 for z_ in(-.20,.0,.225):qv.append(prim('torus',LEATHER,major_radius=.055+z_*.030,minor_radius=.006,location=(0,0,z_)))
 random.seed(9);FE=flat('feather',(.62,.58,.50),.9);AW=flat('arrow',(.42,.28,.13),.7)
 for i in range(9):
  a_=random.uniform(0,6.28);r_=random.uniform(0,.036);x_,y_=cos(a_)*r_,sin(a_)*r_;h_=random.uniform(.27,.33);qv.append(prim('cylinder',AW,radius=.0042,depth=.54,vertices=6,location=(x_,y_,h_-.27)))
  for k_ in range(3):
   t_=k_*2.094+a_;fe=mesh_obj('Feather',[(x_,y_,h_-.10),(x_+cos(t_)*.017,y_+sin(t_)*.017,h_-.085),(x_+cos(t_)*.017,y_+sin(t_)*.017,h_-.02),(x_,y_,h_-.008)],[(0,1,2,3)]);rest(fe);fe.data.materials.append(FE);qv.append(fe)
 QM=Matrix.Translation(Vector((-.045*W,.185*W,sh-.075*W)))@Matrix.Rotation(radians(-34),4,'Y')@Matrix.Rotation(radians(8),4,'X')
 bpy.ops.object.select_all(action='DESELECT')
 qv.append(prim('cylinder',LQ,radius=.046,depth=.012,vertices=20,location=(0,0,-.255)));C.view_layer.update()
 for o in qv:o.matrix_world=QM@o.matrix_world
 C.view_layer.update()
 for o in qv:HARD.append(rigid(o,'Spine1'))
if 'scabbard' in WEAR:
 LS=material('scabbard','leather',(.30,.16,.09),6,val=.8,bump=1.2);SM=Matrix.Translation(Vector((.212*W*HIPS,-.035*W,belt-.035)) if 'sword' in TOOLS else Vector((.232*W*HIPS,-.085*W,belt-.225)))@Matrix.Rotation(radians(15 if 'sword' in TOOLS else 34),4,'X')@Matrix.Rotation(radians(5),4,'Y');V=[];F=[]
 for z_,w_ in((0,.031),(-.70,.024),(-.76,.012)):V+=[(-.010,-w_,z_),(.010,-w_,z_),(.010,w_,z_),(-.010,w_,z_)]
 for r in range(2):F+=[(r*4+k,r*4+(k+1)%4,(r+1)*4+(k+1)%4,(r+1)*4+k) for k in range(4)]
 sb=mesh_obj('Scabbard',V,F);rest(sb);sb.data.materials.append(LS);bv=sb.modifiers.new('b','BEVEL');bv.width=.006;bv.segments=3;tp=prim('cube',BRASS,size=1,location=(0,0,-.735));tp.scale=(.026,.038,.06);mo=prim('cube',BRASS,size=1,location=(0,0,-.015));mo.scale=(.026,.070,.035);XT=[]
 if 'sword' not in TOOLS:                                   # the sword is in it
  g1=prim('cube',BRASS,size=1,location=(0,0,.013));g1.scale=(.022,.14,.02);h1=prim('cylinder',LEATHER,radius=.014,depth=.15,vertices=12,location=(0,0,.096));p1=prim('uv_sphere',BRASS,radius=.024,segments=16,ring_count=10,location=(0,0,.185));p1.scale=(.75,1,.85);XT=[g1,h1,p1]
 C.view_layer.update()
 for o in(sb,tp,mo,*XT):o.matrix_world=SM@o.matrix_world
 C.view_layer.update()
 for o in(sb,tp,mo,*XT):HARD.append(rigid(o,'Hips'))
 if 'cape' in WEAR:                                       # only the cape feels the scabbard: pressed between tunic and cape it would jam both
  collide(sb,.008)
  for nm_,who_ in(('for-tunic',[hit]),('for-cape',[back]+([tun,hit] if RCUT else []))):
   cl_=bpy.data.collections.new(nm_);s.collection.children.link(cl_);[cl_.objects.link(o) for o in who_];(tun if nm_=='for-tunic' else cp).modifiers['cloth'].collision_settings.collection=cl_
if 'pouch' in WEAR:                                        # one flat bag with a flap and two loops, against the hip, hanging from the belt
 ta=radians(237);r0=rad[int(round(ta/(2*pi)*len(rad)))%len(rad)];LP=flat('pouch',(.20,.095,.04),.8);LD=flat('pouchlid',(.13,.058,.024),.8);R=20;pp=[]
 V=[];F=[];pr=[(-.002,.036,.010),(-.012,.042,.018),(-.040,.048,.025),(-.070,.050,.028),(-.095,.044,.025),(-.112,.028,.015),(-.118,.004,.003)]
 for z_,a_,b_ in pr:
  for k in range(R):t=k/R*2*pi;c_,s_=cos(t),sin(t);sq=lambda x:abs(x)**.7*(1 if x>0 else -1);V.append((sq(c_)*a_*W,sq(s_)*b_*W,z_*W))
 for q in range(len(pr)-1):F+=[(q*R+k,q*R+(k+1)%R,(q+1)*R+(k+1)%R,(q+1)*R+k) for k in range(R)]
 F+=[tuple(range(R))[::-1]];pc=mesh_obj('Pouch',V,F);rest(pc);pc.data.materials.append(LP);pp.append(pc)
 V=[];F=[];n_=9
 for q in range(8):
  u_=q/7;y_=-(.012+.020*sin(min(1,u_*1.5)*pi/2))*W;z_=(.002-.062*u_)*W;w_=(.041+.009*sin(u_*pi*.8))*W*(1 if u_<.7 else 1-.55*((u_-.7)/.3)**2)
  for k in range(n_):x_=k/(n_-1)*2-1;V.append((x_*w_,y_+.012*W*x_*x_,z_))
 for q in range(7):F+=[(q*n_+k,q*n_+k+1,(q+1)*n_+k+1,(q+1)*n_+k) for k in range(n_-1)]
 fl_=mesh_obj('Pouchlid',V,F);so=fl_.modifiers.new('t','SOLIDIFY');so.thickness=.004;so.offset=1;rest(fl_);fl_.data.materials.append(LD);pp.append(fl_)
 for x_ in(-.024,.024):
  o=prim('cube',LD,size=1,location=(x_*W,.0,.016*W));o.data.transform(Matrix.Diagonal((.010*W,.016*W,.060*W,1)));pp.append(o)
 for o in pp:
  for p_ in o.data.polygons:p_.use_smooth=True
 PM=Matrix.Translation(Vector((cos(ta)*(r0+.022*W),sin(ta)*(r0+.022*W),belt-.022)))@Matrix.Rotation(ta+pi/2,4,'Z');C.view_layer.update()
 for o in pp:o.matrix_world=PM@o.matrix_world
 C.view_layer.update()
 for o in pp:HARD.append(rigid(o,'LowerBack'))
if BL.get('buckle','brass')!='none':
 buckle=prim('cylinder',(BRASS if BL.get('buckle','brass')=='brass' else IRON),radius=.026,depth=.010,vertices=20,location=(0,-rad[30]-.012,belt),rotation=(pi/2,0,0));HARD.append(rigid(buckle,'LowerBack'))
if BK in('sash','cord') or BL.get('tail'):                  # loose ends hanging from the knot
 kx=.035*W;tl=[]
 for q_,(dx,ln_) in enumerate(((0,.20),(.028,.15))):
  w0={'leather':.013,'sash':.017,'cord':.006}[BK];V=[(kx+dx+sg_*w0*(1+.25*r/5),-rad[30]-.014-.012*sin(r*.9+q_),belt-.004-ln_*Z*r/5) for r in range(6) for sg_ in(-1,1)];ob=mesh_obj('Beltend',V,[(2*r,2*r+1,2*r+3,2*r+2) for r in range(5)]);ob.data.materials.append(bo.data.materials[0]);so=ob.modifiers.new('t','SOLIDIFY');so.thickness=.006;[setattr(p_,'use_smooth',True) for p_ in ob.data.polygons];rest(ob);HARD.append(rigid(ob,'LowerBack'))
if SOL:
 brow=htop-.105;R=40;V=[];F=[];K=12                              # iron bowl
 for r in range(K+1):
  a=r/K*pi/2
  for k in range(R):t=k/R*2*pi;V.append((hc.x+cos(t)*(hx+.013)*cos(a)**.8,hc.y+.004+sin(t)*(hy+.016)*cos(a)**.8,brow+(htop-brow+.026)*sin(a)))
 for r in range(K):
  for k in range(R):F.append((r*R+k,r*R+(k+1)%R,(r+1)*R+(k+1)%R,(r+1)*R+k))
 bowl=mesh_obj('Helmet',V,F);[setattr(p,'use_smooth',True) for p in bowl.data.polygons];rest(bowl);bowl.data.materials.append(IRON);so=bowl.modifiers.new('t','SOLIDIFY');so.thickness=.004;HARD.append(rigid(bowl,'Head'))
 V=[];F=[];n=18                                                # flared neck guard
 for r in range(4):
  for k in range(n):t=radians(12+156*k/(n-1));e=r/3;V.append((hc.x+cos(t)*(hx+.014+.050*e),hc.y+.004+sin(t)*(hy+.018+.062*e),brow-.004-.050*e**.6-(.022*e)))
 for r in range(3):
  for k in range(n-1):F.append((r*n+k,r*n+k+1,(r+1)*n+k+1,(r+1)*n+k))
 ng=mesh_obj('Neckguard',V,F);[setattr(p,'use_smooth',True) for p in ng.data.polygons];rest(ng);ng.data.materials.append(IRON);so=ng.modifiers.new('t','SOLIDIFY');so.thickness=.004;HARD.append(rigid(ng,'Head'))
 V=[];F=[]                                                     # brass brow band
 for dz,o_ in((-.012,.016),(-.002,.024),(.012,.016)):
  for k in range(R):t=k/R*2*pi;V.append((hc.x+cos(t)*(hx+o_),hc.y+.004+sin(t)*(hy+o_+.003),brow+dz))
 for r in range(2):
  for k in range(R):F.append((r*R+k,r*R+(k+1)%R,(r+1)*R+(k+1)%R,(r+1)*R+k))
 bb=mesh_obj('Brow',V,F);[setattr(p,'use_smooth',True) for p in bb.data.polygons];bb.data.materials.append(BRASS);HARD.append(rigid(bb,'Head'))
 for sg in(-1,1):                                              # cheek plates
  pts=[(-.010,.0),(-.075,.0),(-.090,-.045),(-.070,-.085),(-.040,-.105),(-.018,-.070)];V=[(hc.x+sg*(hx+.010-.030*(-z/.105)**1.5-.010*max(0,-y-.05)/.04),hc.y+y+.012,brow-.006+z) for y,z in pts]
  ck=mesh_obj('Cheek',V,[tuple(range(6)) if sg>0 else tuple(range(6))[::-1]]);rest(ck);ck.data.materials.append(IRON);so=ck.modifiers.new('t','SOLIDIFY');so.thickness=.006;so.offset=0;bv=ck.modifiers.new('b','BEVEL');bv.width=.003;HARD.append(rigid(ck,'Head'))
 random.seed(2);V=[];F=[]                                      # horsehair crest, front to back
 for i in range(1500):
  a=radians(random.uniform(18,168));p=Vector((hc.x+random.gauss(0,.007),hc.y+.004-cos(a)*(hy+.016),brow+(htop-brow+.022)*sin(a)));d=Vector((random.gauss(0,.10),-cos(a)*.75+random.gauss(0,.07),sin(a)+.25)).normalized()*random.uniform(.060,.078);w=Vector((.0016,.0012,0));b=len(V);V+=[p-w,p+w,p+d+w*.6,p+d-w*.6];F.append((b,b+1,b+2,b+3))
 cr=mesh_obj('Crest',V,F);cr.data.materials.append(flat('horsehair',(.50,.030,.022),.55));HARD.append(rigid(cr,'Head'))
 bpy.ops.object.select_all(action='DESELECT')
 # curved shield, in the space of the left hand
 V=[];F=[];n,mz=17,13;U=[]
 for r in range(mz):
  for k in range(n):u=k/(n-1)*2-1;v=r/(mz-1)*2-1;a=u*.62;V.append((sin(a)*.54,-cos(a)*.54+.54,v*.52));U.append(((u+1)/2,(v+1)/2))
 for r in range(mz-1):
  for k in range(n-1):F.append((r*n+k,r*n+k+1,(r+1)*n+k+1,(r+1)*n+k))
 sc=mesh_obj('Shield',V,F);[setattr(p,'use_smooth',True) for p in sc.data.polygons];ul=sc.data.uv_layers.new()
 for l in sc.data.loops:ul.data[l.index].uv=U[l.vertex_index]
 m=flat('paint',(1,1,1),.45);x=m.node_tree.nodes.new('ShaderNodeTexImage');x.image=bpy.data.images.load(str(TX/'shield.png'));m.node_tree.links.new(x.outputs[0],m.node_tree.nodes['Principled BSDF'].inputs[0]);back=flat('plank',(.24,.13,.06),.8);sc.data.materials.append(m);sc.data.materials.append(back);so=sc.modifiers.new('t','SOLIDIFY');so.thickness=.012;so.offset=1;so.material_offset=1
 bs=prim('uv_sphere',BRASS,radius=.082,segments=24,ring_count=12,location=(0,-.004,0),scale=(1,.62,1.1));bs.parent=sc
 # pilum
 sp=[prim('cylinder',WOOD,radius=.012,depth=1.25,vertices=10,location=(0,0,-.10)),prim('cylinder',IRON,radius=.0055,depth=.55,vertices=8,location=(0,0,.79)),prim('cone',IRON,radius1=.016,depth=.09,vertices=8,location=(0,0,1.10)),prim('cone',WOOD,radius1=.014,radius2=.028,depth=.09,vertices=10,location=(0,0,.50))]
 for o in sp[1:]:o.parent=sp[0];o.matrix_parent_inverse=sp[0].matrix_world.inverted()
 HAND=[(sc,'Left'),(sp[0],'Right')]
else:HAND=[]
if BEAM:
 sk=prim('cube',WOOD,size=1);sk.data.transform(Matrix.Diagonal((.10,1.15,.10,1)));s2=prim('cube',WOOD,size=1,location=(.105,.05,.01));s2.data.transform(Matrix.Diagonal((.09,1.0,.09,1)));s2.parent=sk;WOOD.node_tree.nodes['Principled BSDF'].inputs[0].default_value=(.50,.30,.13,1);HAND=[(sk,'Shoulder')]
elif clip=='carry':
 # a grain sack: round belly, folds running into a tied neck, a frayed mouth; lies along y, the neck in front
 PR=[(-.462,.004),(-.460,.036),(-.442,.044),(-.420,.032),(-.402,.0155),(-.345,.0145),(-.288,.0155),(-.272,.030),(-.250,.060),(-.212,.092),(-.160,.112),(-.095,.123),(-.02,.127),(.06,.127),(.135,.121),(.195,.108),(.240,.086),(.268,.054),(.280,.020),(.282,.002)];R=56;V=[];F=[];random.seed(5);PQ=[]
 for a_,b_ in zip(PR,PR[1:]):PQ+=[a_,((a_[0]+b_[0])/2,(a_[1]+b_[1])/2+.0012)]
 PQ.append(PR[-1])
 for y,q_ in PQ:
  fold=max(0,1-abs(y+.338)/.13)*(.45 if abs(y+.345)<.055 else 1);seam=max(0,1-abs(y-.27)/.05)
  for k in range(R):
   f_=k/R*2*pi;g_=q_*(1+fold*.16*cos(9*f_+y*20)+seam*.05*cos(7*f_)+.030*sin(3*f_+y*17)+.022*sin(5*f_-y*31)*(q_>.05));V.append((cos(f_)*g_*1.10,y+.006*sin(4*f_)*(y<-.43),sin(f_)*g_*(.94 if q_>.05 else 1)))
 for a_ in range(len(PQ)-1):F+=[(a_*R+k,a_*R+(k+1)%R,(a_+1)*R+(k+1)%R,(a_+1)*R+k) for k in range(R)]
 sk=mesh_obj('Sack',V,F);[setattr(p_,'use_smooth',True) for p_ in sk.data.polygons];sk.data.materials.append(material('sack','sack',(1.15,.95,.70),3,bump=1,val=1.2));bm=bmesh.new();bm.from_mesh(sk.data);bmesh.ops.recalc_face_normals(bm,faces=bm.faces);bm.to_mesh(sk.data);bm.free();rest(sk)
 sk.name='Sack';sk.data.attributes.remove(sk.data.attributes['rest']);rest(sk)
 HAND=[(sk,'Shoulder')]
if 'axe' in TOOLS:
 hf=prim('cylinder',WOOD,radius=.014,depth=.62,vertices=10);hh=mesh_obj('Axe',[(0,-.02,.20),(0,-.17,.14),(0,-.19,.30),(0,-.02,.28),(0,.03,.20),(0,.03,.28)],[(0,1,2,3),(4,0,3,5)]);rest(hh);hh.data.materials.append(IRON);so=hh.modifiers.new('t','SOLIDIFY');so.thickness=.022;so.offset=0;hh.parent=hf;HAND=[(hf,'Tool')]
 if 'torch' in TOOLS:
  tp=prim('cylinder',WOOD,radius=.014,depth=.5,vertices=8);FL=flat('fire',(1,.5,.12));bb=FL.node_tree.nodes['Principled BSDF'];bb.inputs['Emission Color'].default_value=(1,.36,.06,1);bb.inputs['Emission Strength'].default_value=9;fl=prim('uv_sphere',FL,radius=.06,segments=12,ring_count=8,location=(0,0,.32),scale=(1,1,1.8));fl.parent=tp;HAND.append((tp,'Torch'))
elif 'sword' in TOOLS:
 hf=prim('cylinder',LEATHER,radius=.014,depth=.168,vertices=12);hf.data.transform(Matrix.Translation((0,0,-.002)));pm_=prim('uv_sphere',BRASS,radius=.024,segments=16,ring_count=10,location=(0,0,-.100));pm_.scale=(.75,1,.85);pm_.parent=hf;bl=mesh_obj('Blade',[(-.0,-.024,.097),(0,.024,.097),(0,.018,.80),(0,0,.88),(0,-.018,.80)],[(0,1,2,3,4)]);rest(bl);bl.data.materials.append(IRON);so=bl.modifiers.new('t','SOLIDIFY');so.thickness=.007;so.offset=0;bl.parent=hf;gd=prim('cube',BRASS,size=1,location=(0,0,.089));gd.scale=(.022,.14,.02);gd.parent=hf;HAND=[(hf,'Tool')]
elif clip=='hammer':
 hf=prim('cylinder',WOOD,radius=.0155,depth=.80,vertices=12);hh=prim('cube',IRON,size=1,location=(0,0,.365));hh.scale=(.072,.165,.072);hh.name='Hammerhead';hh.data.materials.clear();hh.data.materials.append(flat('forged',(.085,.082,.082),.52,.55));hh.parent=hf;HAND=[(hf,'Tool')]
if BASKET:
 WK=material('wicker','sack',(1.0,.66,.36),3,bump=1.5,val=1.0);bk=mesh_obj('Basket',[],[]);V=[];F=[];R=28;pr=[(.0,.0),(.125,.0),(.150,.06),(.168,.13),(.176,.135),(.160,.125),(.145,.10),(0,.10)]
 for r,(w_,z_) in enumerate(pr):
  for k in range(R):t=k/R*2*pi;V.append((cos(t)*w_*1.15,sin(t)*w_*.85,z_-.07))
 for r in range(len(pr)-1):
  for k in range(R):F.append((r*R+k,r*R+(k+1)%R,(r+1)*R+(k+1)%R,(r+1)*R+k))
 bk.data.from_pydata(V,[],F);bk.data.materials.append(WK);rest(bk);random.seed(8);fc=RC.get('basket_color',(.62,.20,.05))
 for i in range(26):
  a_=random.uniform(0,2*pi);r_=random.uniform(0,.125);fr=prim('uv_sphere',flat(f'fruit{i%3}',tuple(c_*(.8+.25*(i%3)) for c_ in fc),.5),radius=random.uniform(.028,.036),segments=12,ring_count=8,location=(cos(a_)*r_*1.1,sin(a_)*r_*.85,.045+random.uniform(0,.03)-(r_/.125)**2*.02));fr.parent=bk
 if RC.get('basket_way') in('hand','lug'):                 # a bent hazel rod as a handle
  V=[];F=[];RN=26
  for a_ in range(RN):
   t_=a_/(RN-1)*pi;c_=Vector((cos(t_)*.187,0,.060+sin(t_)*.172));o_=Vector((cos(t_),0,sin(t_)))
   for b_ in range(8):s_=b_/8*2*pi;V.append(c_+o_*cos(s_)*.0085+Vector((0,1,0))*sin(s_)*.0085)
  for a_ in range(RN-1):F+=[(a_*8+b_,a_*8+(b_+1)%8,(a_+1)*8+(b_+1)%8,(a_+1)*8+b_) for b_ in range(8)]
  hr=mesh_obj('Handle',V,F);hr.data.materials.append(flat('wood',(.20,.11,.05),.8));rest(hr);hr.parent=bk
 if EARS:                                                  # two woven loops at the rim, wide enough for a hand
  for sg in(1,-1):
   V=[];F=[];RN=22;f0=radians(RC.get('ear',20));P_=[]
   for a_ in range(RN):t_=a_/(RN-1)*pi;f_=f0+radians(16)*cos(t_);k_=1+.10*sin(t_)**.6;P_.append(Vector((.202*cos(f_)*k_*sg,.152*sin(f_)*k_,.052+.080*max(0,sin(t_))**.45)))
   for a_ in range(RN):
    d_=(P_[min(RN-1,a_+1)]-P_[max(0,a_-1)]).normalized();u_=d_.cross(Vector((0,0,1)));u_=u_.normalized() if u_.length>1e-4 else Vector((1,0,0));w_=u_.cross(d_)
    for b_ in range(8):s_=b_/8*2*pi+a_*.5;r_=.0095*(1+.10*cos(3*s_));V.append(P_[a_]+u_*cos(s_)*r_+w_*sin(s_)*r_)
   for a_ in range(RN-1):F+=[(a_*8+b_,a_*8+(b_+1)%8,(a_+1)*8+(b_+1)%8,(a_+1)*8+b_) for b_ in range(8)]
   hr=mesh_obj('Handle',V,F);[setattr(p_,'use_smooth',True) for p_ in hr.data.polygons];hr.data.materials.append(flat('wood',(.24,.135,.06),.8));rest(hr);hr.parent=bk
 HAND=[(bk,'Basket')]
if 'bow' in TOOLS:
 V=[];F=[];R=8;n=25;BW=flat('bow',(.10,.042,.016),.5)
 for i in range(n):
  u=i/(n-1)*2-1;y=.20*u*u-.05*max(0,abs(u)-.85)/.15;z_=u*.62;rr=.013*(1-.6*abs(u))
  for k in range(R):t=k/R*2*pi;V.append((cos(t)*rr,y+sin(t)*rr,z_))
 for i in range(n-1):
  for k in range(R):F.append((i*R+k,i*R+(k+1)%R,(i+1)*R+(k+1)%R,(i+1)*R+k))
 bw=mesh_obj('Bow',V,F);bw.data.materials.append(BW);[setattr(p,'use_smooth',True) for p in bw.data.polygons];st=mesh_obj('String',[Vector((cos(k_/6*2*pi)*.0034,.155+sin(k_/6*2*pi)*.0034,z_)) for z_ in(-.61,0,.61) for k_ in range(6)],[(r_*6+k_,r_*6+(k_+1)%6,(r_+1)*6+(k_+1)%6,(r_+1)*6+k_) for r_ in(0,1) for k_ in range(6)]);STR=st;V=[(cos(k_/8*2*pi)*.005,y_,sin(k_/8*2*pi)*.005) for y_ in(.36,-.36) for k_ in range(8)];F=[(k_,(k_+1)%8,8+(k_+1)%8,8+k_) for k_ in range(8)]+[tuple(range(8))];nf_=len(F);b_=len(V);V+=[(cos(k_/6*2*pi)*.0105,-.352,sin(k_/6*2*pi)*.0105) for k_ in range(6)]+[(0,-.405,0)];F+=[(b_+k_,b_+(k_+1)%6,b_+6) for k_ in range(6)]+[tuple(b_+k_ for k_ in range(6))];nt_=len(F)
 for k_ in range(3):a_=k_*2*pi/3+.5;b_=len(V);V+=[(cos(a_)*r_,y_,sin(a_)*r_) for r_,y_ in((.004,.235),(.021,.262),(.021,.330),(.004,.345))];F.append((b_,b_+1,b_+2,b_+3))
 ARR=mesh_obj('Arrow',V,F);[ARR.data.materials.append(m_) for m_ in(WOOD,IRON,flat('fletch',(.66,.62,.54),.9))];rest(ARR)
 for i_,p_ in enumerate(ARR.data.polygons):p_.material_index=0 if i_<nf_ else 1 if i_<nt_ else 2
 ARR.parent=bw;ARR.scale=(.001,.001,.001);st.data.materials.append(flat('string',(.92,.88,.76),.6));st.parent=bw;HAND.append((bw,'Bow'))

if OUT=='hammer':
 T_=LOAD['stake'][0]*S;sk_=prim('cylinder',flat('stake',(.36,.22,.10),.8),radius=.034,depth=T_.z,vertices=11);sk_.data.transform(Matrix.Translation((0,0,-T_.z/2)));random.seed(3);[setattr(v,'co',Vector((v.co.x*random.uniform(.86,1.12),v.co.y*random.uniform(.86,1.12),v.co.z+(random.uniform(-.006,.003) if v.co.z>-.05 else 0)))) for v in sk_.data.vertices];sk_.matrix_world=Matrix.Translation(LOAD['stake'][0]*S);collide(sk_,.010);HAND.append((sk_,'Stake'))
if 'stick' in TOOLS:
 st_=prim('cylinder',flat('staff',(.23,.13,.06),.7),radius=.0135,depth=1.42*S,vertices=9);st_.data.transform(Matrix.Translation((0,0,.71*S)));HAND.append((st_,'Stick'))
if 'shield' in TOOLS:                                      # a round shield held by a bar behind its iron boss: painted leather over boards, iron rim
 RS=.325*S;V=[];F=[];n_=48;rr=[0,.08,.16,.24,.32,.40,.48,.56,.64,.72,.80,.88,.96,1.]
 for r_ in rr[1:]:
  for k_ in range(n_):a_=k_/n_*2*pi;V.append((cos(a_)*r_*RS,sin(a_)*r_*RS,.045*(1-r_*r_)))
 V.append((0,0,.045));F=[(len(V)-1,k_,(k_+1)%n_) for k_ in range(n_)]+[(r_*n_+k_,(r_+1)*n_+k_,(r_+1)*n_+(k_+1)%n_,r_*n_+(k_+1)%n_) for r_ in range(len(rr)-2) for k_ in range(n_)]
 sh_=mesh_obj('Shield',V,F);[setattr(p_,'use_smooth',True) for p_ in sh_.data.polygons];rest(sh_);SC=RC.get('shield',{});[sh_.data.materials.append(battered(material(f'shield{q_}','leather',c_,5,sat=.12,val=2.3,bump=1.),RS)) for q_,c_ in enumerate(SC.get('colours',((1.,.86,.60),(.17,.27,.52))))]
 for p_ in sh_.data.polygons:p_.material_index=int((p_.center.x>0)!=(p_.center.y>0))
 WB=flat('boards',(.20,.115,.055),.8);WD=flat('boards-dark',(.085,.045,.02),.9)
 # the back is bare: boards, a long bar for the fist, a hollow behind the boss
 V=[];F=[]
 for r_ in(.215,.60,.985):
  for k_ in range(n_):a_=k_/n_*2*pi;V.append((cos(a_)*r_*RS,sin(a_)*r_*RS,.045*(1-r_*r_)-.010))
 F=[(r_*n_+k_,r_*n_+(k_+1)%n_,(r_+1)*n_+(k_+1)%n_,(r_+1)*n_+k_) for r_ in range(2) for k_ in range(n_)];bk_=mesh_obj('Shieldback',V,F);bk_.data.materials.append(WB);rest(bk_)
 JO=[prim('cube',WD,size=1,location=(x_*RS,0,-.004),scale=(.006,2*RS*sqrt(max(.01,.93-x_*x_)),.018)) if False else (x_,) for x_ in(-.75,-.5,-.25,.25,.5,.75)]
 LN=[]
 for (x_,) in JO:
  h_=RS*sqrt(.94-x_*x_);q_=mesh_obj('Joint',[(x_*RS-.0028,-h_,.045*(1-.94)-.0125),(x_*RS+.0028,-h_,.045*(1-.94)-.0125),(x_*RS+.0028,0,.045*(1-x_*x_)-.0125),(x_*RS-.0028,0,.045*(1-x_*x_)-.0125),(x_*RS+.0028,h_,.045*(1-.94)-.0125),(x_*RS-.0028,h_,.045*(1-.94)-.0125)],[(0,1,2,3),(3,2,4,5)]);q_.data.materials.append(WD);rest(q_);LN.append(q_)
 hl=prim('cylinder',WD,radius=RS*.225,depth=.004,vertices=28,location=(0,0,.026));bar=prim('cube',WOOD,size=1,location=(0,0,-.020));bar.data.transform(Matrix.Diagonal((.030,RS*1.72,.016,1)));C.view_layer.update()
 bo_=prim('uv_sphere',IRON,radius=.066,segments=24,ring_count=12);[setattr(v_.co,'z',max(0,v_.co.z)) for v_ in bo_.data.vertices];bo_.data.transform(Matrix.Translation((0,0,.042))@Matrix.Diagonal((1,1,.75,1)));rg_=prim('torus',IRON,major_radius=.074,minor_radius=.008);rg_.data.transform(Matrix.Translation((0,0,.044))@Matrix.Diagonal((1,1,.5,1)));C.view_layer.update()
 for o_ in(bk_,*LN,hl,bar,bo_,rg_,prim('torus',IRON,major_radius=RS,minor_radius=.0095,location=(0,0,-.003)),prim('cylinder',LEATHER,radius=.013,depth=.13,vertices=12,location=(0,0,-.045),rotation=(pi/2,0,0)),*[prim('uv_sphere',IRON,radius=.0085,segments=10,ring_count=6,location=(cos(k_*pi/4+.39)*RS*.86,sin(k_*pi/4+.39)*RS*.86,.012)) for k_ in range(8)]):o_.parent=sh_
 HAND.append((sh_,'Shield'))
math_exp=lambda x:2.718281828**x
def place_hand(k=0):
 if OPEN is not None:                                       # the fingers let go of the string and take the next arrow
  if not skin.data.shape_keys:skin.shape_key_add(name='Basis');kb_=skin.shape_key_add(name='open');kb_.data.foreach_set('co',OPEN)
  u_=TIMES[k];skin.data.shape_keys.key_blocks['open'].value=ease(u_,.52,.60)*(1-ease(u_,.71,.79)) if OUT=='hammer' else 1-ease(u_,.112,.146) if u_<.4 else ease(u_,.657,.678)
 """puts every held thing where the puppet has it in kept picture k"""
 C.view_layer.update();i=AT[k]
 def grip(sd):
  hm_=rig.pose.bones[sd+'Hand'].matrix@bone(sd+'Hand').matrix_local.inverted();hq=hm_.to_quaternion();ax_=AXES.get(sd,[]);zz=(ax_[i%len(ax_)] if len(ax_)>=N and ax_[i%len(ax_)] is not None else hq@KN[sd]).normalized();o_=hq@HD[sd];yy=-(o_-zz*o_.dot(zz)).normalized();return hm_@GC[sd],Matrix((yy.cross(zz),yy,zz)).transposed()
 for o,kd in HAND:
  if kd in('Basket','Shoulder'):
   o.matrix_world=LOAD[i]
   if o.name=='Sack':                                       # full of grain: both ends hang, the middle lies flat on the shoulder, everything gives a little at each step
    if 'form' not in LOAD:LOAD['form']=[v.co.copy() for v in o.data.vertices]
    g_=LOAD['give'][i];g2=LOAD['give2'][i]
    for v,c0 in zip(o.data.vertices,LOAD['form']):
     t_=c0.y/.29;mid=max(0,1-(t_/.62)**2);z=c0.z-(.075+.070*(g_ if t_<0 else 2.6*g2)+(.062 if t_>0 else 0))*t_*t_+(.010-(.036+.036*g_)*max(0,min(1,(c0.z+.10)/.20)))*mid;v.co=(c0.x*(1+.10*mid),c0.y*(1+.02*g_),z)
     if c0.y<-.262 and i in LOAD.get('neck',{}):              # the neck goes where the fist takes it
      ro_,ti_=LOAD['neck'][i];s_=min(1,(-.262-c0.y)/.034);s_=s_*s_*(3-2*s_);R_=Vector((0,-1,0)).rotation_difference(ti_);v.co=v.co.lerp(ro_+R_@Vector((c0.x,c0.y+.283,c0.z)),s_)
    C.view_layer.update()
    from mathutils.bvhtree import BVHTree
    dg=C.evaluated_depsgraph_get();e_=skin.evaluated_get(dg);tm=e_.to_mesh();bt=BVHTree.FromPolygons([e_.matrix_world@v.co for v in tm.vertices],[tuple(p_.vertices) for p_ in tm.polygons]);e_.to_mesh_clear();mw=LOAD[i];mi=mw.inverted();gap=.012
    push=[Vector() for _ in o.data.vertices]                 # the filling goes where the shoulder is not
    for k_,(v,c0) in enumerate(zip(o.data.vertices,LOAD['form'])):
     if c0.y<-.258:continue                                  # never the neck in the hand
     w_=mw@v.co;q_=bt.find_nearest(w_,.09)
     if q_[0] is None:continue
     s_=(w_-q_[0]).dot(q_[1])
     if s_<gap and (s_>=0 or -s_>.6*(w_-q_[0]).length):push[k_]=q_[0]+q_[1]*gap-w_
    nb=LOAD.setdefault('near',{})
    if not nb:
     for e in o.data.edges:a_,b_=e.vertices;nb.setdefault(a_,[]).append(b_);nb.setdefault(b_,[]).append(a_)
    for _ in range(5):                                       # softly passed on to the cloth around, never less than needed
     soft_=[(push[k_]+sum((push[x] for x in nb[k_]),Vector()))/(1+len(nb[k_])) if k_ in nb else push[k_] for k_ in range(len(push))]
     push=[p_ if p_.length>q__.length else q__ for p_,q__ in zip(push,soft_)]
    R3_=mi.to_3x3()
    for v,p_ in zip(o.data.vertices,push):v.co=v.co+R3_@p_
    o.data.update()
  elif kd=='Stick':tp,ax_=LOAD['stick'][i];o.matrix_world=Matrix.Translation(tp)@ax_.to_track_quat('Z','Y').to_matrix().to_4x4()
  elif kd=='Stake':o.matrix_world=Matrix.Translation(LOAD['stake'][0]*S+Vector((0,0,LOAD['dip'].get(i,0))))
  elif kd=='Tool':
   p_,R3=grip('Right')
   if i in LOAD.get('face',{}):                             # the striking face looks where the blow goes, however the wrist turns
    z_=R3.col[2].normalized();y_=(LOAD['face'][i]-z_*LOAD['face'][i].dot(z_)).normalized();R3=Matrix((y_.cross(z_),y_,z_)).transposed()
   o.matrix_world=Matrix.Translation(p_)@R3.to_4x4()@Matrix.Translation((0,0,.0 if 'sword' in TOOLS else .105 if OUT=='hammer' else .12))
  elif kd=='Shield':                                         # its face looks where the arm turns it, the bar lies in the fist
   p_,R3=grip('Left');z_=R3.col[2].normalized();n_=Vector(LOAD['shield'][i]);n_=(n_-z_*n_.dot(z_)).normalized();o.matrix_world=Matrix.Translation(p_+n_*.045)@Matrix((z_.cross(n_),z_,n_)).transposed().to_4x4()
  elif kd=='Torch':p_,R3=grip('Left');o.matrix_world=Matrix.Translation(p_)@R3.to_4x4()@Matrix.Translation((0,0,.16))
  elif kd=='Bow':
   p_,R3=grip('Left')
   if not SHOOT:o.matrix_world=Matrix.Translation(p_)@R3.to_4x4()@Matrix.Rotation(radians(-90),4,'Z') if False else Matrix.Translation(p_)@Matrix.Rotation(radians(-20),4,'Z')@Matrix.Rotation(radians(62),4,'X')@Matrix.Rotation(radians(8),4,'Y');continue
   b_,tip,pull,nock=LOAD['bow'][i];o.matrix_world=Matrix.Translation(p_)@Matrix.Rotation(radians(-tip),4,'X')
   if 'limbs' not in LOAD:LOAD['limbs']=[v.co.copy() for v in o.data.vertices]
   kick=-.10 if nock==2 else 0;lo_,hi_=0.,1.4               # a string keeps its length: the limbs come back exactly as far as it pulls them
   for _ in range(30):
    dr=(lo_+hi_)/2
    if (.61*(1-.20*dr*.968))**2+max(0,pull-.149-.22*dr*.968)**2>.61**2:lo_=dr
    else:hi_=dr
   if pull<.156:dr=0
   for v,c0 in zip(o.data.vertices,LOAD['limbs']):t_=(c0.z/.62)**2;v.co=(c0.x,c0.y+(.22*dr+kick*.4)*t_,c0.z*(1-.20*dr*t_))
   o.data.update();tz=.61*(1-.20*dr*.968);ty=.149+(.22*dr+kick*.4)*.968          # tied to the tips, also when they spring forward
   for n_,v_ in enumerate(STR.data.vertices):h__=n_//6-1;c_=n_%6/6*2*pi;v_.co=(cos(c_)*.0034,(pull if h__==0 else ty)+sin(c_)*.0034,h__*tz if h__ else .055)          # round: seen equally well from every side
   STR.data.update();ARR.scale=(1,1,1) if nock==1 else (.001,.001,.001);ARR.location=(0,pull-.36 if nock==1 else -.52,.055)          # 2: just gone
   if i in LOAD.get('arrow',{}):C.view_layer.update();tail,way=LOAD['arrow'][i];ARR.scale=(1,1,1);ARR.matrix_world=Matrix.Translation(tail+way*.36)@way.to_track_quat('-Y','Z').to_matrix().to_4x4()
   else:ARR.rotation_euler=(0,0,0)
# ---------- finish surfaces ----------
if SOL:                                                       # the part of the tunic under the mail is never seen
 vg=tun.vertex_groups.new(name='seen')
 for v in tun.data.vertices:
  a_=max((v.co-Vector((arm.head_local.x*g_,arm.head_local.y,arm.head_local.z))).dot(Vector((ad.x*g_,ad.y,ad.z))) if v.co.x*g_>.15 else -1 for g_ in(-1,1))
  if v.co.z<.765*Z or a_>.125:vg.add([v.index],1,'REPLACE')
 mk=tun.modifiers.new('mask','MASK');mk.vertex_group='seen'
for o in SOFT:
 su=o.modifiers.new('fine','SUBSURF');su.levels=su.render_levels=1;so=o.modifiers.new('t','SOLIDIFY');so.thickness=.0045;so.offset=1
for sl in skin.material_slots:
 b=next((n for n in sl.material.node_tree.nodes if n.type=='BSDF_PRINCIPLED'),None)
 if b and b.inputs[0].links:
  t=sl.material.node_tree;mu=t.nodes.new('ShaderNodeMixRGB');mu.blend_type='MULTIPLY';mu.inputs[0].default_value=1;mu.inputs[2].default_value=(.86,.62,.46,1);t.links.new(b.inputs[0].links[0].from_socket,mu.inputs[1]);t.links.new(mu.outputs[0],b.inputs[0]);b.inputs['Roughness'].default_value=.55
hair=next((o for o in bpy.data.objects if any(k in o.name for k in('short0','braid','afro')) and o.type=='MESH'),None)
if hair:
 for sl in hair.material_slots:
  tr=sl.material.node_tree;b=next((n for n in tr.nodes if n.type=='BSDF_PRINCIPLED'),None)
  if b and b.inputs[0].links:mu=tr.nodes.new('ShaderNodeMixRGB');mu.blend_type='MULTIPLY';mu.inputs[0].default_value=1;mu.inputs[2].default_value=(*RC.get('hair_color',(.50,.30,.19)),1);tr.links.new(b.inputs[0].links[0].from_socket,mu.inputs[1]);tr.links.new(mu.outputs[0],b.inputs[0]);b.inputs['Roughness'].default_value=.6
if hair and not SOL and not {'veil','hood','helmet'}&set(WEAR):exec(compile((here/'hair.py').read_text(encoding='utf8'),'hair.py','exec'))
if hair and (SOL or 'veil' in WEAR or 'hood' in WEAR or 'helmet' in WEAR):hair.hide_render=True
(work/'wear.json').write_text(json.dumps({'hem':hem_ if not SOL else .52*Z,'sleeve_x':arm.head_local.x+.02,'neck':bone('Neck').head_local.z-.01,'head':[hc.x,hc.y,htop,W]}))
print('SAY built',[(o.name,len(o.data.vertices)) for o in SOFT],round(time.time()-T0,1))
if 'still' in A:
 for o in SOFT:o.modifiers.remove(o.modifiers['cloth'])
 LOOPS=1;END=2;KEEP_=1
else:
 if 'shield' in TOOLS and RCUT and NS==KEEP:   # the cloak feels the shield: a plain disc goes where the shield will be, step by step
  px=prim('cylinder',WOOD,radius=.325*S,depth=.05,vertices=32);px.data.transform(Matrix.Translation((0,0,.012)));px.name='Shieldfeel';px.hide_render=True;px.rotation_mode='QUATERNION';so_=next(o_ for o_,k_ in HAND if k_=='Shield')
  for f in range(1,END+1):
   s.frame_set(f);place_hand((f-PRE-1)%NS if f>PRE else 0);px.location=so_.matrix_world.translation;q_=so_.matrix_world.to_quaternion()
   if f>1 and q_.dot(px.rotation_quaternion)<0:q_.negate()
   px.rotation_quaternion=q_;px.keyframe_insert('location',frame=f);px.keyframe_insert('rotation_quaternion',frame=f)
  collide(px,.012);cl_=bpy.data.collections.get('for-cape');cl_ and cl_.objects.link(px);s.frame_set(1);print('SAY shield felt')
 for f in range(1,END+1):s.frame_set(f)
print('SAY simulated',END,round(time.time()-T0,1))
# ---------- keep one finished loop as plain meshes ----------
out=bpy.data.collections.new('OUT');s.collection.children.link(out)
src=[skin]+SOFT+HARD+[o for o in bpy.data.objects if o.type=='MESH' and o.name.startswith('Human.') and not o.hide_render]
hands=[]
for o,_ in HAND:hands+=[o]+list(o.children)
def grab(o):
 dg=C.evaluated_depsgraph_get();e=o.evaluated_get(dg);me=bpy.data.meshes.new_from_object(e,preserve_all_data_layers=True,depsgraph=dg);me.transform(e.matrix_world);return me
def co_(me):a=np.empty(len(me.vertices)*3,'f4');me.vertices.foreach_get('co',a);return a
boots=next(o for o in HARD if o.name.startswith('Boots'));lows=[];STIFF=[o for o in src+hands if not o.modifiers or o.parent_type=='BONE' or o in hands];STIFF=[o for o in STIFF if o not in SOFT and o is not skin and o.name not in('String','Sack','Bow','Fur') and not any(m.type in('ARMATURE','CLOTH') for m in o.modifiers)];PLACE={o.name:[] for o in STIFF}
SWING=[];SB=[o for o in HARD if o.name.startswith('Scabbard')] and [sb,tp,mo,*XT];SPIV=[]
base={};SIM={o.name:[[],[]] for o in SOFT}                     # cloth of the last two loops, step by step
for lp in(0,1):
 for j_ in range(NS+1):
  s.frame_set(PRE+1+NS*max(0,LOOPS-2+lp)+j_)
  for o in SOFT:
   me=grab(o);SIM[o.name][lp].append(co_(me))
   if o.name in base:bpy.data.meshes.remove(me)
   else:base[o.name]=me
def draped(n,t):
 x=t*NS;a=int(x);u=x-a;q=[(1-u)*SIM[n][lp][a]+u*SIM[n][lp][min(NS,a+1)] for lp in(0,1)];w=max(0,(t-.62)/.38);w=w*w*(3-2*w);return q[1]*(1-w)+q[0]*w      # the end of the loop melts into the loop before, so the cloth closes
rig.animation_data_clear();ARMED=[(m,o) for o in SOFT for m in o.modifiers]
for m,o in ARMED:m.show_viewport=False                       # the cloth is known; only body and gear are posed from here on
def held_gap():
 """cm between the inside of each closed hand and the nearest thing it could be holding; a hand must never close round nothing"""
 dg=C.evaluated_depsgraph_get();worst={}
 for sd in('Left','Right'):
  if not GRIPS[sd] or(SHOOT and sd=='Right'):continue
  p_=rig.pose.bones[sd+'Hand'].matrix@bone(sd+'Hand').matrix_local.inverted()@GC[sd];best=9.
  for o_,_ in HAND:
   for q_ in[o_]+list(o_.children):
    if q_.type!='MESH':continue
    e_=q_.evaluated_get(dg);l_=e_.matrix_world.inverted()@p_;ok_,c_,n_,_i=e_.closest_point_on_mesh(l_)
    if ok_:best=min(best,(e_.matrix_world@c_-p_).length)
  worst[sd]=round(best*100,1)
 return worst
GAP={}
for k in range(KEEP):
 apply(rig,L[AT[k]]);C.view_layer.update();place_hand(k);C.view_layer.update()
 if k%6==0:
  for sd_,g_ in held_gap().items():GAP[sd_]=max(GAP.get(sd_,0),g_)
 for o in STIFF:PLACE[o.name].append([round(x,5) for r in o.evaluated_get(C.evaluated_depsgraph_get()).matrix_world for x in r])
 for o in [o for o in src+hands if o not in STIFF]:
  if o in SOFT:me=base[o.name].copy();me.vertices.foreach_set('co',draped(o.name,TIMES[k]).astype('f4'));me.update()
  else:me=grab(o)
  if RC.get('hair_style')=='braid' and o is hair and not {'veil','hood'}&set(WEAR):
   hb=rig.pose.bones['Head'];m_=hb.matrix@hb.bone.matrix_local.inverted();n0=m_@nape;c=co_(me).reshape(-1,3);t_=np.clip((n0.z-c[:,2])/(.26*W),0,1.2)**1.4;ph=2*pi*TIMES[k]
   c[:,0]+=.055*W*t_*sin(ph-1.1);c[:,1]+=(.014*sin(2*ph-1.4)+.010)*W*t_;me.vertices.foreach_set('co',c.ravel());me.update()
  if o in SOFT and o.name=='Tunic' and(any(q.name in('Belt','Fur','Strap') for q in HARD)):
   from mathutils.bvhtree import BVHTree
   TK=BVHTree.FromPolygons([v.co for v in me.vertices],[tuple(p.vertices) for p in me.polygons])
  if o in SOFT and o.name=='Tunic' and SB:
   m_=np.array(PLACE[SB[0].name][k]).reshape(4,4);top_v=Vector(m_[:3,3]);ax_v=(Vector(m_[:3,:3]@np.array([0,0,-1.]))).normalized();hq_=(rig.pose.bones['Hips'].matrix@bone('Hips').matrix_local.inverted()).to_quaternion();turn_=hq_@Vector((0,-1,0));need_=0
   for a_ in range(0,43,3):
    d_v=Quaternion(turn_,radians(-a_))@ax_v if (Quaternion(turn_,radians(-10))@ax_v).dot(hq_@Vector((1,0,0)))>ax_v.dot(hq_@Vector((1,0,0))) else Quaternion(turn_,radians(a_))@ax_v;need_=a_;bad_=0
    for z_ in(.15,.28,.40,.52,.64,.76):
     p_=top_v+d_v*z_;h_=TK.ray_cast(p_+(hq_@Vector((.4,0,0))),hq_@Vector((-1,0,0)),.4)
     if h_[0] is not None and h_[3]<.4 and (p_-h_[0]).dot(hq_@Vector((1,0,0)))<.022:bad_=1;break
    if not bad_:break
   SWING.append(need_);SPIV.append((top_v.copy(),turn_.copy(),-1 if (Quaternion(turn_,radians(-10))@ax_v).dot(hq_@Vector((1,0,0)))>ax_v.dot(hq_@Vector((1,0,0))) else 1))
  if o.name=='Belt' and not SOL:                             # the belt goes round whatever the cloth does at the waist
   c=co_(me).reshape(-1,3);R_=40;m_=c.mean(0);bq=[(rig.pose.bones[b_].matrix@bone(b_).matrix_local.inverted()).to_quaternion() for b_ in('Hips','Spine')];BQ=bq[0].slerp(bq[1],.5);BM=np.array(BQ.to_matrix());d_=(c-m_)@BM;r_=np.hypot(d_[:,0],d_[:,1]);an_=np.arctan2(d_[:,1],d_[:,0]);need=np.zeros(R_)
   for a_ in range(R_):
    t_=a_/R_*2*pi;u_=BQ@Vector((cos(t_),sin(t_),0));near_=[z_ for z_,x_ in zip(d_[:,2],an_) if cos(x_-t_)>.985] or [0.]
    hits=[TK.ray_cast(Vector(m_)+BQ@Vector((0,0,z_)),u_,.40)[3] for z_ in(min(near_),sum(near_)/len(near_),max(near_))];need[a_]=max([h_ for h_ in hits if h_] or [0])
   need=np.maximum(need,(np.roll(need,1)+np.roll(need,-1))/2);x_=(an_%(2*pi))/(2*pi)*R_;i_=x_.astype(int)%R_;f_=x_-np.floor(x_);nd=need[i_]*(1-f_)+need[(i_+1)%R_]*f_
   mid_=np.zeros(R_);cnt=np.zeros(R_);np.add.at(mid_,i_,r_);np.add.at(cnt,i_,1);mid_=(mid_/np.maximum(cnt,1))[i_];out_=np.clip(nd+.0075-mid_,-.07,.05)*np.where(nd>.03,1,0);s_=1+out_/np.maximum(r_,.05);d_[:,0]*=s_;d_[:,1]*=s_;c=(m_+d_@BM.T).astype('f4');     # as tight as the cloth allows, measured in the belt's own tilted plane
   me.vertices.foreach_set('co',c.ravel());me.update()
  if o.name=='Strap':                                        # lies on the cloth
   c=co_(me).reshape(-1,3)
   for a_ in range(len(c)):
    b_=Vector(c[a_]);q_,n_,_i,_d=TK.find_nearest(b_,.12)
    if q_ is not None:c[a_]=np.array(q_+n_*.007)
   me.vertices.foreach_set('co',c.ravel());me.update()
  if o.name=='Fur':                                          # the collar sits on the shoulders, only the hair tips stand off
   c=co_(me).reshape(-1,3)
   for a_ in range(0,len(c)-2,3):
    b_=Vector((c[a_]+c[a_+1])/2);q_,n_,_i,_d=TK.find_nearest(b_,.14)
    if q_ is not None:c[a_:a_+3]+=np.array(q_+n_*.003-b_)
   me.vertices.foreach_set('co',c.ravel());me.update()
  if o is boots:lows.append(co_(me).reshape(-1,3)[:,2].min())
  n=bpy.data.objects.new(f'F{k:02d}.{o.name}',me);n['frame']=k;out.objects.link(n);n.hide_render=k>0
if SWING:                                                    # a heavy thing: follows softly, never jumps
 a_=np.array(SWING,float);a_=np.maximum(a_,np.maximum(np.roll(a_,1),np.roll(a_,-1)))
 for _ in range(3):a_=.25*np.roll(a_,1)+.5*a_+.25*np.roll(a_,-1)
 print('SAY scabbard out',[round(float(x)) for x in a_])
 for k,(pv,tv,sg_) in enumerate(SPIV):
  T_=np.array(Matrix.Translation(pv)@Matrix.Rotation(radians(sg_*float(a_[k])),4,tv)@Matrix.Translation(-pv))
  for o in SB:PLACE[o.name][k]=[round(float(x),5) for x in (T_@np.array(PLACE[o.name][k]).reshape(4,4)).ravel()]
if SB and any(o.name=='Cape' for o in SOFT):                # the cape lies over the scabbard, never through it
 for k in range(KEEP):
  o=bpy.data.objects.get(f'F{k:02d}.Cape')
  if o is None:continue
  m_=np.array(PLACE[SB[0].name][k]).reshape(4,4);p0=m_[:3,3];ax_=m_[:3,:3]@np.array([0,0,-1.]);le=.80;hc_=np.array(L[AT[k]][1]);c=co_(o.data).reshape(-1,3);on=np.clip((c-p0)@ax_/le,0,1)[:,None]*le*ax_+p0
  ou=c-hc_;ou[:,2]=0;ou/=np.maximum(np.linalg.norm(ou,axis=1),1e-6)[:,None];d_=c-on;h_=(d_*ou).sum(1);sd_=np.linalg.norm(d_-h_[:,None]*ou,axis=1);fall=np.clip(1-sd_/.17,0,1);fall=fall*fall*(3-2*fall);c+=(np.clip(.034-h_,0,.30)*np.where(h_>-.30,1,0)*fall)[:,None]*ou;o.data.vertices.foreach_set('co',c.astype('f4').ravel());o.data.update()
low=float(np.median(sorted(lows)[:max(1,len(lows)//2)]));print('SAY ground',round(low,4),'spread',round(float(max(lows)-min(lows)),4))
for me in {o.data for o in out.objects}:me.transform(Matrix.Translation((0,0,-low)))
for o in STIFF:
 dg=C.evaluated_depsgraph_get();me=bpy.data.meshes.new_from_object(o.evaluated_get(dg),preserve_all_data_layers=True,depsgraph=dg);n=bpy.data.objects.new(f'R00.{o.name}',me);out.objects.link(n)
 for q in PLACE[o.name]:q[11]=round(q[11]-low,5)
wx=up=dn=0.                                                   # how much room the figure needs, seen from above at 45 degrees from eight sides
for k in range(KEEP):
 C_=[co_(o.data).reshape(-1,3)[::7] for o in out.objects if o.name.startswith(f'F{k:02d}.')]
 for o in out.objects:
  if o.name.startswith('R00.'):m=np.array(PLACE[o.name[4:]][k]).reshape(4,4);c=co_(o.data).reshape(-1,3)[::5];C_.append(c@m[:3,:3].T+m[:3,3])
 c=np.concatenate(C_)
 for d in range(8):a=radians(45*d);x=c[:,0]*cos(a)-c[:,1]*sin(a);y=c[:,0]*sin(a)+c[:,1]*cos(a)+c[:,2];wx=max(wx,float(abs(x).max()));up=max(up,float(y.max()));dn=max(dn,float(-y.min()))
for o in [o for o in bpy.data.objects if o.name not in out.objects]:bpy.data.objects.remove(o,do_unlink=True)
(work/f'{OUT}.step.json').write_text(json.dumps({'stride':round(STEP,4),'seconds':round(SEC,3),'frames':KEEP,'times':None if AT==[i*N//KEEP for i in range(KEEP)] else [round(t*SEC,3) for t in TIMES],'room':[wx,up,dn],'gap':GAP,'turn':{sd:round(max(abs(turned(*L[a_],sd)) for a_ in AT)) for sd in('Left','Right')},'hands':{k:[round(max(b for b,_ in v)),round(100*max(m for _,m in v),1)] for k,v in BENDS.items()},'stiff':PLACE}));bpy.ops.wm.save_as_mainfile(filepath=str(work/f'{OUT}.blend'),compress=False);print('SAY saved',round(time.time()-T0,1))

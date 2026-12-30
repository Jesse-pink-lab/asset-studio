# Renders every movement of one person from eight sides into one sheet, plus a close look. Called by studio/make.py.
import bpy,sys,json,time
from math import *
from pathlib import Path
from mathutils import Vector,Matrix
T0=time.time();A=sys.argv[sys.argv.index('--')+1:];work=Path(A[0]);CLIP=A[2];KS=[int(x) for x in A[3].split(',')];CLOSE='close' in A;G=json.loads(Path(A[1]).read_text(encoding='utf8'));RC=json.loads((work/'recipe.json').read_text(encoding='utf8'))
P,SC=G['px'],G['scale'];EL=G.get('elevation');TURN=G.get('turn',0)          # EL: a true view from that height; without it the old game's 45 degrees with the picture stretched
GY,GZ=(sin(radians(EL)),cos(radians(EL))) if EL else (1,1)                 # how long a step into the picture and a man's height look
def scene():
 bpy.ops.wm.read_factory_settings(use_empty=True);s=bpy.context.scene;s.render.engine='CYCLES';s.cycles.use_denoising=True;s.cycles.max_bounces=4
 p=bpy.context.preferences.addons['cycles'].preferences
 for kind in('OPTIX','CUDA','HIP','METAL','ONEAPI'):          # the fastest card there is; without one the processor does it, slowly
  try:p.compute_device_type=kind;p.refresh_devices()
  except TypeError:continue
  if any(d.type==kind for d in p.devices):break
 else:kind=''
 for d in p.devices:d.use=d.type==kind
 s.cycles.device='GPU' if kind else 'CPU'
 s.view_settings.view_transform='AgX';s.view_settings.look='AgX - Medium High Contrast';s.view_settings.exposure=.30
 s.world=bpy.data.worlds.new('w');s.world.use_nodes=True;w=s.world.node_tree;b=w.nodes['Background'];b.inputs[1].default_value=.9
 tc,sp,mr,mx=[w.nodes.new('ShaderNode'+k) for k in('TexCoord','SeparateXYZ','MapRange','MixRGB')];w.links.new(tc.outputs['Generated'],sp.inputs[0]);w.links.new(sp.outputs[2],mr.inputs[0]);mr.inputs[1].default_value=-.06;mr.inputs[2].default_value=.10;w.links.new(mr.outputs[0],mx.inputs[0]);mx.inputs[1].default_value=(.60,.45,.28,1);mx.inputs[2].default_value=(.58,.70,.92,1);w.links.new(mx.outputs[0],b.inputs[0])
 bpy.ops.object.light_add(type='SUN');l=bpy.context.object;l.rotation_euler=Vector((1,.45,-1.12)).to_track_quat('-Z','Y').to_euler();l.data.energy=6.4;l.data.color=(1,.82,.58);l.data.angle=radians(3);return s
ST=json.loads((work/f'{CLIP}.step.json').read_text())
def load(clip):
 """only the pictures of this batch: what bends is a mesh per picture, what is stiff is one mesh and a place per picture"""
 want={f'F{k:02d}.' for k in KS}
 with bpy.data.libraries.load(str(work/(clip+'.blend'))) as (src,dst):dst.objects=[o for o in src.objects if o.partition('.')[0]+'.' in want or o.startswith('R00.')]     # a clip may have more than 99 pictures
 fr={k:[] for k in KS};one=Matrix.Identity(4)
 for m in bpy.data.materials:                                            # under-trousers: brown wool in long folds, not smooth pale linen
  if not m.name.startswith('braies') or m.get('folds'):continue
  m['folds']=1;t=m.node_tree;b=t.nodes['Principled BSDF'];N=lambda k:t.nodes.new('ShaderNode'+k);old=b.inputs['Base Color'].links[0].from_socket;at=N('Attribute');at.attribute_name='rest';mp=N('Mapping');mp.inputs['Scale'].default_value=(24,24,3.2);t.links.new(at.outputs['Vector'],mp.inputs[0]);no=N('TexNoise');no.inputs['Scale'].default_value=1;no.inputs['Detail'].default_value=2.5;no.inputs['Distortion'].default_value=.6;t.links.new(mp.outputs[0],no.inputs[0])
  r=N('MapRange');r.inputs[1].default_value=.34;r.inputs[2].default_value=.62;r.inputs[3].default_value=.45;r.inputs[4].default_value=1.12;t.links.new(no.outputs[0],r.inputs[0]);x=N('MixRGB');x.blend_type='MULTIPLY';x.inputs[0].default_value=1;x.inputs[2].default_value=(.40,.27,.17,1);t.links.new(old,x.inputs[1]);y=N('MixRGB');y.blend_type='MULTIPLY';y.inputs[0].default_value=1;t.links.new(x.outputs[0],y.inputs[1]);t.links.new(r.outputs[0],y.inputs[2]);t.links.new(y.outputs[0],b.inputs['Base Color'])
  bu=N('Bump');bu.inputs['Strength'].default_value=1.;bu.inputs['Distance'].default_value=.022;t.links.new(no.outputs[0],bu.inputs['Height']);l=b.inputs['Normal'].links
  if l:t.links.new(l[0].from_socket,bu.inputs['Normal'])
  t.links.new(bu.outputs[0],b.inputs['Normal'])
 for o in dst.objects:
  o.data['part']=o.name.partition('.')[2]
  if o.name.startswith('R00.'):
   for k in KS:
    q=ST['stiff'][o.name[4:]][k]
    if abs(q[0])+abs(q[1])+abs(q[2])<.02:continue                      # put away: made tiny
    fr[k].append((o.data,Matrix([q[0:4],q[4:8],q[8:12],q[12:16]])))
  else:fr[int(o.name.partition('.')[0][1:])].append((o.data,one))
 return fr
def meshes():return {m for fr in frames.values() for k in fr.values() for m,_ in k}
def colours(v):
 """another colour of the same cloth without simulating again"""
 for m in bpy.data.materials:
  for part,c in v.items():
   if part=='trim':
    if m.node_tree and 'TRIM' in m.node_tree.nodes:m.node_tree.nodes['TRIM'].inputs[2].default_value=(*c,1)
   elif m.name.split('.')[0]==part:
    n=next((n for n in m.node_tree.nodes if n.bl_idname=='ShaderNodeMixRGB' and n.name!='TRIM' and n.blend_type=='MULTIPLY' and not n.inputs[2].links and n.inputs[1].links and n.inputs[1].links[0].from_node.bl_idname=='ShaderNodeHueSaturation'),None)
    if n:n.inputs[2].default_value=(*c,1)
PT=work/'paint'
TEX=[]
def painted():
 """wraps the painted views round the figure, each piece from its own layer, by where each point sits on the standing body"""
 import numpy as np
 F=json.loads((PT/'frame.json').read_text());mats={}
 have={f.stem.split('-',1)[1] for f in (PT/'base').glob('front-*.png')}
 if 1:
  for me in meshes():
   part=me.get('part','');kd='Hair' if part.startswith(('Human','Strands','Scalp')) else part.split('.')[0]
   if 'rest' not in me.attributes or kd not in have or kd=='Hat' or 'low-poly' in part or 'eyebrow' in part:continue
   n=len(me.vertices);now=np.empty(n*3,'f4');r=np.empty(n*3,'f4');me.vertices.foreach_get('co',now);me.attributes['rest'].data.foreach_get('vector',r);me.vertices.foreach_set('co',r);me.update();no=np.empty(n*3,'f4');me.vertices.foreach_get('normal',no);me.vertices.foreach_set('co',now);me.update()
   no=no.reshape(-1,3);S=lambda x:(lambda t:t*t*(3-2*t))(np.clip(x,0,1)).astype('f4');cloth_=kd in('Tunic','veil','hood','Cape')
   me.attributes.new('pback','FLOAT','POINT').data.foreach_set('value',S(.5+no[:,1]*2.2));me.attributes.new('pside','FLOAT','POINT').data.foreach_set('value',S((np.abs(no[:,0])-.80)/.15)*S((.5-np.abs(no[:,1]))/.2)*(1. if cloth_ else 0.))
   HEAD_=kd in('Skin','Hair') and (PT/'base'/'face-front.png').exists()
   if HEAD_:
    J=json.loads((PT/'head.json').read_text());rr=r.reshape(-1,3);dv=rr-np.array([J['x'],J['y'],J['z']],'f4');dv/=np.linalg.norm(dv,axis=1,keepdims=True)+1e-6;dd=dv*(1. if part.startswith(('Human','Strands','Scalp')) else .35)+no*(0. if part.startswith(('Human','Strands','Scalp')) else .65);dd/=np.linalg.norm(dd[:,:2],axis=1,keepdims=True)+1e-6
    w4=np.stack([np.clip(-dd[:,1],0,1),np.clip(dd[:,0],0,1),np.clip(dd[:,1],0,1),np.clip(-dd[:,0],0,1)],1)**3;w4/=w4.sum(1,keepdims=True)+1e-6
    for i_,n_ in enumerate(('hF','hL','hB','hR')):me.attributes.new(n_,'FLOAT','POINT').data.foreach_set('value',w4[:,i_].astype('f4'))
    me.attributes.new('hM','FLOAT','POINT').data.foreach_set('value',S((rr[:,2]-J['low'])/(.035)))
   for si,m in enumerate(me.materials):
    if not m:continue
    key=(kd,m.name)
    if key not in mats:
     m=m.copy();mats[key]=m;t=m.node_tree;b=next((x for x in t.nodes if x.type=='BSDF_PRINCIPLED'),None)
     if b:
      N=lambda k:t.nodes.new('ShaderNode'+k);L=t.links.new;at=N('Attribute');at.attribute_name='rest';sp=N('SeparateXYZ');L(at.outputs['Vector'],sp.inputs[0])
      def axis(o,c,sg):q=N('MapRange');q.clamp=False;q.inputs[1].default_value=c-sg*F['size']/2;q.inputs[2].default_value=c+sg*F['size']/2;L(o,q.inputs[0]);return q.outputs[0]
      _t=RC['wear'].get('tunic',{});_z=json.loads((work/'wear.json').read_text())['hem'];_k=(_t.get('flare',.055)+.01)/max(.1,.965-_z);_a=.165+_k*.965      # how far behind the middle the painted back lies, height by height
      def pic(side,o,sg,c):cb=N('CombineXYZ');L(axis(o,c,sg),cb.inputs[0]);dt=N('VectorMath');dt.operation='DOT_PRODUCT';L(at.outputs['Vector'],dt.inputs[0]);SD=o is sp.outputs[1];dt.inputs[1].default_value=(0,0 if SD else (sin(F['tilt']) if side=='front' else -sin(F['tilt'])),cos(F['tilt'])+(_k*sin(F['tilt']) if SD else 0));L(axis(dt.outputs['Value'],F['v']+(_a*sin(F['tilt']) if SD else 0),1),cb.inputs[1]);tx=N('TexImage');tx.extension='EXTEND';L(cb.outputs[0],tx.inputs[0]);TEX.append((tx,side,kd));return tx.outputs[0]
      def mix(attr,a,c):p=N('Attribute');p.attribute_name=attr;mx=N('MixRGB');L(p.outputs['Fac'],mx.inputs[0]);L(a,mx.inputs[1]);L(c,mx.inputs[2]);return mx.outputs[0]
      fb=mix('pback',pic('front',sp.outputs[0],1,F['x']),pic('back',sp.outputs[0],-1,F['x']))
      body_=mix('pside',fb,pic('back',sp.outputs[1],1,0.))
      if HEAD_:
       hs=J['size'];tot=None
       for side,o,sg,c0,at_ in(('front',0,1,J['x'],'hF'),('left',1,1,J['y'],'hL'),('back',0,-1,J['x'],'hB'),('right',1,-1,J['y'],'hR')):
        cb=N('CombineXYZ')
        for ax_,(o_,c_,g_) in enumerate(((o,c0,sg),(2,J['z'],1))):q=N('MapRange');q.clamp=False;q.inputs[1].default_value=c_-g_*hs/2;q.inputs[2].default_value=c_+g_*hs/2;L(sp.outputs[o_],q.inputs[0]);L(q.outputs[0],cb.inputs[ax_])
        tx=N('TexImage');tx.extension='EXTEND';L(cb.outputs[0],tx.inputs[0]);TEX.append((tx,'face-'+side,None));wa=N('Attribute');wa.attribute_name=at_;mu=N('VectorMath');mu.operation='SCALE';L(tx.outputs[0],mu.inputs[0]);L(wa.outputs['Fac'],mu.inputs['Scale'])
        if tot is None:tot=mu.outputs[0]
        else:ad=N('VectorMath');ad.operation='ADD';L(tot,ad.inputs[0]);L(mu.outputs[0],ad.inputs[1]);tot=ad.outputs[0]
       body_=mix('hM',body_,tot)
      L(body_,b.inputs[0])
    me.materials[si]=mats[key]
 print('SAY painted',sorted(have),flush=True)
def dip(look):
 """puts the paintings of one version on the figure"""
 for tx,side,kd in TEX:
  if kd is None:
   f=PT/look/f'{side}.png';tx.image=bpy.data.images.load(str(f if f.exists() else PT/'base'/f'{side}.png'),check_existing=True);continue
  f=PT/look/f'{side}-{kd}.png';f=f if f.exists() else PT/look/f"{'back' if side=='front' else 'front'}-{kd}.png";tx.image=bpy.data.images.load(str(f),check_existing=True)
def scalp():
 """under a veil or hood the head is pressed in a little wherever it would come through, so there is never a hole to look into"""
 import numpy as np
 from mathutils.bvhtree import BVHTree
 for k,fr in frames[CLIP].items():
  vl=next((m for m,_ in fr if m.get('part','').split('.')[0] in('veil','hood')),None);sk=next((m for m,_ in fr if m.get('part','').startswith('Skin')),None)
  if vl is None or sk is None:continue
  n=len(vl.vertices);a=np.empty(n*3,'f4');vl.vertices.foreach_get('co',a);bt=BVHTree.FromPolygons(a.reshape(-1,3).tolist(),[tuple(p.vertices) for p in vl.polygons]);n=len(sk.vertices);c=np.empty(n*3,'f4');sk.vertices.foreach_get('co',c);c=c.reshape(-1,3);r=np.empty(n*3,'f4');sk.attributes['rest'].data.foreach_get('vector',r);r=r.reshape(-1,3);top=r[:,2].max();hd=np.where(r[:,2]>top-.21)[0];ce=Vector(((c[hd].min(0)+c[hd].max(0))/2).tolist())
  for i in hd:
   p=Vector(c[i].tolist());d=p-ce;l=d.length;h=bt.ray_cast(ce,d.normalized(),.4)
   if h[0] is not None and h[3]<l+.008:c[i]=ce+d.normalized()*max(.03,h[3]-.008)
  sk.vertices.foreach_set('co',c.ravel());sk.update()
def scalp_old():
 """under a veil or hood nothing of the head may poke through"""
 import bmesh
 if 1:
  for me in meshes():
   if not me.get('part','').startswith('Skin') or 'rest' not in me.attributes:continue
   bm=bmesh.new();bm.from_mesh(me);L=bm.verts.layers.float_vector['rest'];top=max(v[L].z for v in bm.verts);y=[v[L].y for v in bm.verts if v[L].z>top-.12];mid=(min(y)+max(y))/2
   bmesh.ops.delete(bm,geom=[v for v in bm.verts if v[L].z>top-.026 or (v[L].z>top-.20 and v[L].y>mid+.030)],context='VERTS');bm.to_mesh(me);bm.free()
import numpy as np
def under():
 """skin that lies under cloth in most pictures is left out, so an elbow or a knee can never come through a sleeve or a skirt"""
 from mathutils.bvhtree import BVHTree
 votes=None;skins=[];hold={}
 for k,fr in frames[CLIP].items():
  sk=next((m for m,_ in fr if m.get('part','').startswith('Skin')),None)
  if not sk:return
  V=[];F=[]
  for m,_ in fr:
   if m.get('part','').split('.')[0] in('Tunic','Boots','veil','hood'):
    b=len(V);n=len(m.vertices);a=np.empty(n*3,'f4');m.vertices.foreach_get('co',a);V+=a.reshape(-1,3).tolist();F+=[tuple(i+b for i in p.vertices) for p in m.polygons]
  if not F or votes is not None and len(sk.vertices)!=len(votes):return
  bt=BVHTree.FromPolygons(V,F);n=len(sk.vertices);votes=np.zeros(n) if votes is None else votes;c=np.empty(n*3,'f4');sk.vertices.foreach_get('co',c);no=np.empty(n*3,'f4');sk.vertices.foreach_get('normal',no);skins.append(sk)
  for i,(p,q) in enumerate(zip(c.reshape(-1,3).tolist(),no.reshape(-1,3).tolist())):
   h=bt.ray_cast(p,q,.09)
   if h[0] is not None:votes[i]+=1
   elif bt.ray_cast(p,[-x for x in q],.03)[0] is not None:votes[i]+=.5                      # just come through
 hid=votes>=.85*len(skins);ed=np.empty(len(skins[0].edges)*2,'i4');skins[0].edges.foreach_get('vertices',ed);ed=ed.reshape(-1,2)
 for _ in range(3):                                          # stay away from the borders of the cloth
  bad=np.zeros(len(hid),bool);x=~hid[ed[:,0]]|~hid[ed[:,1]];bad[ed[x].ravel()]=True;hid&=~bad
 import bmesh
 for sk in skins:
  bm=bmesh.new();bm.from_mesh(sk);bm.verts.ensure_lookup_table();bmesh.ops.delete(bm,geom=[bm.verts[i] for i in np.where(hid)[0]],context='VERTS');bm.to_mesh(sk);bm.free()
 print('SAY hidden skin',int(hid.sum()),'of',len(hid),flush=True)
def surfaces():
 """woven baskets, uneven fruit, leather that is not wet"""
 seen=set()
 if 1:
  for me in meshes():
   for m in me.materials:
    if not m or m.name in seen or not m.node_tree:continue
    seen.add(m.name);t=m.node_tree;b=next((x for x in t.nodes if x.type=='BSDF_PRINCIPLED'),None);n=m.name.split('.')[0];N=lambda k:t.nodes.new('ShaderNode'+k);L=t.links.new
    if not b:continue
    if n=='wicker':
     at=N('Attribute');at.attribute_name='rest';sp=N('SeparateXYZ');L(at.outputs['Vector'],sp.inputs[0]);an=N('Math');an.operation='ARCTAN2';L(sp.outputs[1],an.inputs[0]);L(sp.outputs[0],an.inputs[1]);cb=N('CombineXYZ');L(an.outputs[0],cb.inputs[0]);z=N('Math');z.operation='MULTIPLY';z.inputs[1].default_value=7.;L(sp.outputs[2],z.inputs[0]);L(z.outputs[0],cb.inputs[1])
     br=N('TexBrick');br.offset=.5;br.inputs['Scale'].default_value=3.2;br.inputs['Mortar Size'].default_value=.018;br.inputs['Mortar Smooth'].default_value=1.;br.inputs['Brick Width'].default_value=.62;br.inputs['Row Height'].default_value=.30;br.inputs['Color1'].default_value=(.40,.235,.10,1);br.inputs['Color2'].default_value=(.29,.16,.065,1);br.inputs['Mortar'].default_value=(.05,.026,.012,1);L(cb.outputs[0],br.inputs['Vector']);L(br.outputs['Color'],b.inputs[0])
     bu=N('Bump');bu.inputs['Strength'].default_value=1.;bu.inputs['Distance'].default_value=.012;iv=N('Math');iv.operation='SUBTRACT';iv.inputs[0].default_value=1.;L(br.outputs['Fac'],iv.inputs[1]);L(iv.outputs[0],bu.inputs['Height']);L(bu.outputs[0],b.inputs['Normal'])
     for l in list(b.inputs['Roughness'].links):t.links.remove(l)
     b.inputs['Roughness'].default_value=.8
    elif n.startswith('fruit'):
     c=tuple(b.inputs[0].default_value);at=N('Attribute');at.attribute_name='rest';no=N('TexNoise');no.inputs['Scale'].default_value=26;no.inputs['Detail'].default_value=4;L(at.outputs['Vector'],no.inputs[0]);r=N('ValToRGB');r.color_ramp.elements[0].position=.35;r.color_ramp.elements[1].position=.68;r.color_ramp.elements[0].color=(c[0]*.45,c[1]*.55,c[2]*.5,1);r.color_ramp.elements[1].color=(min(1,c[0]*1.15),min(1,c[1]*1.35),c[2]*1.2,1);L(no.outputs[0],r.inputs[0]);L(r.outputs[0],b.inputs[0]);b.inputs['Roughness'].default_value=.55
    elif n in('stake','wood','staff'):
     c=tuple(b.inputs[0].default_value);at=N('Attribute');at.attribute_name='rest';vm=N('VectorMath');vm.operation='MULTIPLY';vm.inputs[1].default_value=(60,60,5);L(at.outputs['Vector'],vm.inputs[0]);no=N('TexNoise');no.inputs['Scale'].default_value=1.;no.inputs['Detail'].default_value=5;L(vm.outputs[0],no.inputs[0]);r=N('ValToRGB');r.color_ramp.elements[0].position=.36;r.color_ramp.elements[1].position=.66;r.color_ramp.elements[0].color=(c[0]*.38,c[1]*.36,c[2]*.34,1);r.color_ramp.elements[1].color=(min(1,c[0]*1.2),min(1,c[1]*1.2),c[2]*1.15,1);L(no.outputs[0],r.inputs[0]);L(r.outputs[0],b.inputs[0]);bu=N('Bump');bu.inputs['Strength'].default_value=.7;bu.inputs['Distance'].default_value=.006;L(no.outputs[0],bu.inputs['Height']);L(bu.outputs[0],b.inputs['Normal']);b.inputs['Roughness'].default_value=.85
    elif n=='leather':
     for l in list(b.inputs['Roughness'].links):t.links.remove(l)
     b.inputs['Roughness'].default_value=.72
looks={'':{},**{'-'+k:v for k,v in RC.get('colours',{}).items()}}
s=scene();frames={CLIP:load(CLIP)};NF=ST['frames'];n_=len(KS)
wx,up,dn=ST['room']
if EL:up,dn=up*GZ+.09,dn*(GY+.12)+.05
for me in {m for k in frames[CLIP].values() for m,_ in k if m.get('part') in ST['stiff']}:      # thin ends such as a sword's point count too
 a=np.empty(len(me.vertices)*3,'f4');me.vertices.foreach_get('co',a);a=a.reshape(-1,3)[::max(1,len(me.vertices)//3000)]
 for q in ST['stiff'][me['part']]:
  m=np.array(q).reshape(4,4);c=a@m[:3,:3].T+m[:3,3]
  for d in range(8):t=radians(45*d);y=(c[:,0]*sin(t)+c[:,1]*cos(t))*GY+c[:,2]*GZ;wx=max(wx,float(abs(c[:,0]*cos(t)-c[:,1]*sin(t)).max()));up=max(up,float(y.max()));dn=max(dn,float(-y.min()))
wx,up,dn=[x*SC*P for x in(wx,up,dn)];FOOT=int(ceil(dn))+7;C=int(ceil(max(2*wx+14,up+FOOT+7)/10)*10);FOOT+=max(0,int((C-up-FOOT-7)//2));COLS=4096//C;TOT=8*n_;ROWS=-(-TOT//COLS);print('SAY frame',C,'foot',FOOT,'sheet',COLS*C,ROWS*C,flush=True)
def lay_flat(me,M):
 """an object cannot hold a slanted placement, the link to a parent can"""
 global FLAT
 if 'FLAT' not in globals():FLAT=bpy.data.objects.new('flat',None);dark.objects.link(FLAT)
 n=bpy.data.objects.new('p',me);dark.objects.link(n);n.parent=FLAT;n.matrix_parent_inverse=M
def put(col,me,M):n=bpy.data.objects.new('p',me);col.objects.link(n);n.matrix_world=M
sheet,close,dark=[bpy.data.collections.new(n) for n in('sheet','close','dark')];[s.collection.children.link(c) for c in(sheet,close,dark)]
# the real shadow: every picture pressed flat on the ground along the light, on a sheet of its own at half size
SX,SY=1/1.12,.45/1.12;DW=int(ceil((2*wx+up*SX+28)/16)*8);DU,DD=int(ceil((wx+up*SY)/2))+6,int(ceil(wx/2))+6;DH=DU+DD;DX=int(wx/2)+6
if EL:SX,SY=G['shadow'];h_=up/GZ;DW=int(ceil((2*wx+h_*SX+28)/16)*8);DU,DD=int(ceil((wx+h_*SY)*GY/2))+6,int(ceil(wx*GY/2))+6;DH=DU+DD
DC=max(1,min(TOT,4096//DW));DR=-(-TOT//DC)
BK=bpy.data.materials.new('dark');BK.use_nodes=True;BK.node_tree.nodes.clear();em=BK.node_tree.nodes.new('ShaderNodeEmission');em.inputs[0].default_value=(0,0,0,1);BK.node_tree.links.new(em.outputs[0],BK.node_tree.nodes.new('ShaderNodeOutputMaterial').inputs[0]);SHADOWED=False
if not CLOSE:
 for i in range(TOT):
  d,k=divmod(i,n_);x=(i%COLS+.5-COLS/2)*C/P;y=((ROWS/2-i//COLS-1)*C/P+FOOT/P)/GY
  for me,m in frames[CLIP][KS[k]]:put(sheet,me,Matrix.Translation((x,y,0))@Matrix.Rotation(radians(45*d+TURN),4,'Z')@Matrix.Scale(SC,4)@m)
  x=((i%DC-DC/2)*DW+DX)*2/P;y=((DR/2-i//DC-1)*DH+DD)*2/P/GY
  for me,m in frames[CLIP][KS[k]]:lay_flat(me,Matrix.Translation((x,y,0))@Matrix(((1,0,SX,0),(0,1,SY,0),(0,0,.0001,0),(0,0,0,1)))@Matrix.Rotation(radians(45*d+TURN),4,'Z')@Matrix.Scale(SC,4)@m)
else:
 for j,k in enumerate(KS):
  for me,m in frames[CLIP][k]:put(close,me,Matrix.Translation(((j-2.5)*1.32,0,0))@Matrix.Rotation(radians((35,70,-35,40,150,-60)[j%6]),4,'Z')@m)
bpy.ops.mesh.primitive_plane_add(size=60);g=bpy.context.object;s.collection.objects.unlink(g);close.objects.link(g);m=bpy.data.materials.new('ground');m.use_nodes=True;m.node_tree.nodes['Principled BSDF'].inputs[0].default_value=(.16,.13,.08,1);g.data.materials.append(m)
bpy.ops.object.camera_add();c=bpy.context.object;c.data.type='ORTHO';c.data.sensor_fit='HORIZONTAL';c.data.clip_end=200;s.camera=c;e=radians(76);R=s.render
if 'onlydark' not in A:surfaces();under()
if {'veil','hood'}&set(RC['wear']) and 'onlydark' not in A:scalp()
ONLYDARK='onlydark' in A          # the figures stay, only their shadows are drawn again
PAINT=(PT/'base'/'said.txt').exists() and 'plain' not in A and not ONLYDARK
if ONLYDARK:looks={'':{}}
if PAINT:painted();looks={k:v for k,v in looks.items() if not k or (PT/k[1:]/'said.txt').exists()}
print('SAY loaded',round(time.time()-T0,1),flush=True)
for look,cols in looks.items():
 colours({k:v for k,v in cols.items() if k!='look'});nm=RC['name']+look+'-'+CLIP
 if PAINT:dip(look[1:] or 'base')
 if not CLOSE:
  json.dump({'cell':C,'cols':COLS,'foot':FOOT,'ks':KS,'dark':[DW,DH,DC,DX,DU]},open(work/'out'/f'{nm}.batch{KS[0]:02d}.json','w'));sheet.hide_render=False;close.hide_render=dark.hide_render=True;s.cycles.samples=G.get('samples',40);R.film_transparent=True;R.pixel_aspect_x=1 if EL else sqrt(2);R.resolution_x=COLS*C;R.resolution_y=ROWS*C
  e_=radians(90-EL) if EL else pi/4;c.location=(0,-60*sin(e_),60*cos(e_));c.rotation_euler=(e_,0,0);c.data.ortho_scale=COLS*C/P;R.image_settings.file_format='PNG';R.image_settings.color_mode='RGBA';R.filepath=str(work/'out'/f'{nm}.batch{KS[0]:02d}.png')
 else:
  sheet.hide_render=dark.hide_render=True;close.hide_render=False;s.cycles.samples=72;R.film_transparent=False;R.pixel_aspect_x=1;R.resolution_x=2400;R.resolution_y=800;c.location=(0,-20*sin(e),.93+20*cos(e));c.rotation_euler=(e,0,0);c.data.ortho_scale=8.0;R.image_settings.file_format='JPEG';R.image_settings.quality=93;R.filepath=str(work/'out'/f'{nm}-close.jpg')
 if not ONLYDARK:bpy.ops.render.render(write_still=True)
 if not CLOSE and not SHADOWED:
  SHADOWED=True;vl=s.view_layers[0];vl.material_override=BK;sheet.hide_render=True;dark.hide_render=False;s.cycles.samples=8;s.cycles.use_denoising=False;R.pixel_aspect_x=1;R.resolution_x=DC*DW;R.resolution_y=DR*DH
  if not EL:c.location=(0,0,30);c.rotation_euler=(0,0,0)
  c.data.ortho_scale=DC*DW*2/P;R.filepath=str(work/'out'/f'{RC["name"]}-{CLIP}.dark{KS[0]:02d}.png');bpy.ops.render.render(write_still=True);vl.material_override=None;s.cycles.use_denoising=True
 print('SAY done',nm,KS[0],round(time.time()-T0,1),flush=True)
def dye_mask():
 """a second picture at half size that says what is what: red the tunic or gown, green hood, veil and cape, blue hair and beard. With it the game dyes everybody's clothes as it likes"""
 E={}
 def em(c):
  if c not in E:
   m=bpy.data.materials.new('mask');m.use_nodes=True;m.node_tree.nodes.clear();e=m.node_tree.nodes.new('ShaderNodeEmission');e.inputs[0].default_value=(*c,1);m.node_tree.links.new(e.outputs[0],m.node_tree.nodes.new('ShaderNodeOutputMaterial').inputs[0]);E[c]=m
  return E[c]
 for me in meshes():
  p=me.get('part','');k=p.split('.')[0];hue=(1,0,0) if k=='Tunic' else (0,1,0) if k in('hood','veil','Cape') else (0,0,1) if k=='Beard' or p.startswith(('Human','Strands','Scalp')) and 'eyebrow' not in p and 'low-poly' not in p else (0,0,0)
  if not me.materials:me.materials.append(em(hue))
  for i in range(len(me.materials)):me.materials[i]=em(hue)
 sheet.hide_render=False;dark.hide_render=close.hide_render=True;c.data.ortho_scale=COLS*C/P;R.resolution_x=COLS*C;R.resolution_y=ROWS*C          # the shadow had the camera before
 s.view_settings.view_transform='Raw';s.view_settings.look='None';s.view_settings.exposure=0;s.cycles.samples=12;s.cycles.use_denoising=False;R.resolution_percentage=50;R.filepath=str(work/'out'/f'{RC["name"]}-{CLIP}.mask{KS[0]:02d}.png');bpy.ops.render.render(write_still=True);print('SAY mask',round(time.time()-T0,1),flush=True)
if EL and not CLOSE and not ONLYDARK:dye_mask()

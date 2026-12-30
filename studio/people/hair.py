# Hair grown from the scalp: every strand walks over the head step by step, the way it is combed. Run by dress.py.
from mathutils.bvhtree import BVHTree
random.seed(12);sm=lambda x:(lambda t:t*t*(3-2*t))(max(0,min(1,x)))
yf=min(v.y for v in hv if v.z>htop-.12*W);yb=max(v.y for v in hv if v.z>htop-.12*W);STY=RC.get('hair_style','short');back_=STY=='braid';vol=RC.get('hair_volume',.015 if back_ else .015)*W
def line(c):
 """height of the hairline: forehead, temple, in front of the ear, down to the nape"""
 a=(c.y-yf)/(yb-yf);return htop-(RC.get('hairline',.056)+.060*sm((a-.12)/.20)+.098*sm((a-.52)/.20))*W
def inside(c):
 if abs(c.x-hc.x)>.90*hx and htop-.190*W<c.z<htop-.112*W:return -9                   # the ear
 return (c.z-line(c))/(.020*W)
crown=Vector((hc.x+.012*W,yb-.055*W,htop-.012*W));nape=Vector((hc.x,yb-.012*W,htop-.200*W))
bm=bmesh.new();bm.from_mesh(skin.data);bmesh.ops.delete(bm,geom=[v for v in bm.verts if v.co.z<htop-.28*W],context='VERTS');bmesh.ops.delete(bm,geom=[v for v in bm.verts if inside(v.co)<-1.6],context='VERTS');bmesh.ops.subdivide_edges(bm,edges=bm.edges[:],cuts=3,use_grid_fill=True);bm.normal_update()
thick=lambda c,i:.0006+vol*sm((i-.2)/2.6)*(.62+.38*sm((c.z-htop+.13*W)/(.11*W)))
for v in bm.verts:v.co+=v.normal*thick(v.co,inside(v.co))
for _ in range(3):bmesh.ops.smooth_vert(bm,verts=bm.verts,factor=.4,use_axis_x=True,use_axis_y=True,use_axis_z=True)
bm.normal_update();me=bpy.data.meshes.new('Field');bm.to_mesh(me);tree=BVHTree.FromBMesh(bm)
bmesh.ops.delete(bm,geom=[v for v in bm.verts if inside(v.co)<.55],context='VERTS');cap=bpy.data.meshes.new('Scalp');bm.to_mesh(cap);bm.free();sc_=bpy.data.objects.new('Scalp',cap);s.collection.objects.link(sc_);[setattr(p,'use_smooth',True) for p in cap.polygons];rest(sc_)
HM=flat('hairbase',tuple(c*.22 for c in RC.get('hair_color',(.50,.30,.19))),.85);sc_.data.materials.append(HM);HARD.append(rigid(sc_,'Head'))
def comb(q,n):
 """which way hair lies here"""
 if back_:
  up=sm(-n.y*2.6+.15);w=(nape-q).normalized()*(1-up)+Vector((.12*(q.x-hc.x)/hx,.80,.60))*up
  side=abs(n.x);w+=Vector((0,.9,.0))*side*sm((q.z-htop+.17*W)/(.06*W))
 else:
  part=.020*W+hc.x;r=q-crown;w=r.normalized()+Vector((-r.y,r.x,0)).normalized()*.35*sm(.6-r.length/(.10*W))+Vector((0,-.12,-.55))*sm((r.length-.05*W)/(.08*W))
 w=w-n*w.dot(n);return w.normalized() if w.length>1e-4 else Vector((0,1,0))
fs=[p for p in me.polygons];wt=[p.area*max(0,min(1,(inside(p.center)+.25)/1.1)) for p in fs];pick=random.choices(fs,wt,k=int(RC.get('strands',24000)));ln0=RC.get('hair_length',.070 if back_ else .042)*W;V=[];F=[];ST_=4
for p in pick:
 vs_=[me.vertices[i].co for i in p.vertices];w_=[random.random()+.01 for _ in vs_];q=sum((v*w for v,w in zip(vs_,w_)),Vector())/sum(w_);n=p.normal.copy();e_=sm(inside(q)/2.0);ln=ln0*random.uniform(.6,1.1)*(.45+.55*e_)
 if back_:ln=min(ln,max(.010,(nape-q).length*1.0))
 hw=random.uniform(.00035,.00080)*W;lock=sin(q.x*95/W+q.z*40/W+3*sin(q.y*38/W));lift=random.uniform(.0002,.0011 if back_ else .0030)*W*(1+.5*lock);tilt=random.gauss(0,.05) if back_ else .30*lock+random.gauss(0,.16);b_=len(V);d=comb(q,n);c=q.copy()
 for k_ in range(ST_+1):
  t_=k_/ST_;sd_=d.cross(n).normalized();o_=c+n*(lift*(4*t_*(1-t_)*.6+t_*.55) if t_>0 else 0);wd=hw*(1,1,.9,.6,.12)[k_];V+=[o_-sd_*wd,o_+sd_*wd]
  if k_==ST_:break
  g_=comb(c,n);d=(g_+sd_*tilt).normalized();nx=c+d*(ln/ST_);hit_=tree.find_nearest(nx)
  if hit_[0] is None or (hit_[0]-nx).length>.012*W:c=nx                               # past the hairline: hangs free
  else:
   c=hit_[0];n=hit_[1] if hit_[1].dot(n)>0 else -hit_[1]
 if back_ and (tree.find_nearest(c)[3] or 9)>.012*W:del V[b_:];continue
 for k_ in range(ST_):F.append((b_+2*k_,b_+2*k_+1,b_+2*k_+3,b_+2*k_+2))
# loose locks on top: strands that run together into a point and stand off a little, so the outline is hair and not a cap
LK=RC.get('locks',{'n':170,'lift':.55,'wild':.34,'length':.9} if back_ else {'n':330,'lift':1.,'wild':.55,'length':1.35})
for p in random.choices(fs,wt,k=int(LK['n'])):
 q=p.center.copy();n=p.normal.copy();ln=ln0*LK['length']*random.uniform(.6,1.15)*(.5+.5*sm(inside(q)/2.));up_=random.uniform(.0015,.0085)*W*LK['lift'];turn=random.gauss(0,LK['wild']);path=[];c=q.copy();d=comb(q,n)
 for k_ in range(6):
  t_=k_/5;sd_=d.cross(n).normalized();path.append((c+n*up_*sm(t_*1.4)*(1.15-.4*t_),sd_,n.copy()))
  d=(comb(c,n)+sd_*turn*(.4+t_)).normalized();nx=c+d*(ln/5)-Vector((0,0,.0012*W*t_));hit_=tree.find_nearest(nx)
  if hit_[0] is None or (hit_[0]-nx).length>.012*W:c=nx
  else:c=hit_[0];n=hit_[1] if hit_[1].dot(n)>0 else -hit_[1]
 if back_ and (tree.find_nearest(c)[3] or 9)>.014*W:continue
 wr=random.uniform(.0035,.0075)*W*(.5 if back_ else 1)
 for j_ in range(9 if back_ else 20):
  ox,oz=random.uniform(-1,1),random.uniform(0,.55);hw=random.uniform(.0004,.0008)*W;b_=len(V);end=random.randint(4,5)
  for k_,(c_,sd_,n_) in enumerate(path):
   t_=k_/5;sp_=wr*(1-.88*t_**1.3)*(.45+.55*sm(t_*4));o_=c_+sd_*ox*sp_+n_*oz*sp_;wd=hw*(1,1,1,.85,.55,.1)[k_];V+=[o_-sd_*wd,o_+sd_*wd]
  for k_ in range(end):F.append((b_+2*k_,b_+2*k_+1,b_+2*k_+3,b_+2*k_+2))
hs_=mesh_obj('Strands',V,F);rest(hs_);hs_.data.materials.append(HM);HARD.append(rigid(hs_,'Head'))
if back_:                                                  # of the ready-made hair only the plait is used
 bm=bmesh.new();bm.from_mesh(hair.data);bmesh.ops.delete(bm,geom=[v for v in bm.verts if v.co.z>htop-.236*W or v.co.y<yb-.060*W],context='VERTS');bm.to_mesh(hair.data);bm.free()
else:hair.hide_render=True
if back_:                                                  # the hair gathers at the nape, a ribbon ties the plait
 top_v=[v.co for v in hair.data.vertices];zt=max(v.z for v in top_v);rg=[v for v in top_v if v.z>zt-.030*W];cb=sum(rg,Vector())/len(rg);rx=min(.034*W,max(abs(v.x-cb.x) for v in rg));ry=min(.026*W,max(abs(v.y-cb.y) for v in rg))
 P0=Vector((hc.x,yb-.046*W,htop-.150*W));P1=Vector((cb.x,cb.y,zt-.010*W));V=[];F=[];R=28;K=9
 for r in range(K+1):
  t_=r/K;c_=P0.lerp(P1,t_)+Vector((0,.012*W*sin(pi*t_),0));a_=(.034+.020*sin(pi*min(1,t_*1.6)))*W*(1-t_)+rx*1.02*t_;b__=(.012+.024*sin(pi*min(1,t_*1.3)))*W*(1-t_)+ry*1.05*t_
  for k in range(R):g_=1+.06*sin(k*3.1+r*.4);V.append((c_.x+cos(k/R*2*pi)*a_*g_,c_.y+sin(k/R*2*pi)*b__*g_,c_.z))
 for r in range(K):F+=[(r*R+k,r*R+(k+1)%R,(r+1)*R+(k+1)%R,(r+1)*R+k) for k in range(R)]
 gt=mesh_obj('Strands',V,F);[setattr(p,'use_smooth',True) for p in gt.data.polygons];rest(gt);gt.data.materials.append(HM);HARD.append(rigid(gt,'Head'));RB=flat('ribbon',tuple(RC.get('ribbon',(.42,.06,.04))),.7)
 for dz in(0,.010,.020):
  bpy.ops.mesh.primitive_torus_add(major_radius=rx*1.05,minor_radius=.0062*W,major_segments=28,minor_segments=8,location=(P1.x,P1.y,P1.z+(.006-dz)*W));o=C.object;o.scale=(1,ry/rx*1.12,1);bpy.ops.object.transform_apply(location=False,rotation=False,scale=True);o.name='Ribbon';o.data.materials.append(RB);[setattr(p,'use_smooth',True) for p in o.data.polygons];rest(o);HARD.append(rigid(o,'Head'))

 # the plait gets thinner towards its end, a thread ties it, a small tuft follows
 def plait_end():
  plaithv2_=hair.data.vertices;plaitzb_=min(v.co.z for v in plaithv2_);plaitzt2_=max(v.co.z for v in plaithv2_);plaitle_=(plaitzt2_-plaitzb_)
  import numpy as plaitnp_
  plaitc_=plaitnp_.array([v.co for v in plaithv2_]);plaitorder_=plaitnp_.argsort(plaitc_[:,2]);
  for v,plaitco0_ in zip(plaithv2_,plaitc_):
   plaitt_=max(0,min(1,(plaitzb_+.42*plaitle_-plaitco0_[2])/(.42*plaitle_)))
   if plaitt_>0:
    plaitnear_=plaitc_[plaitnp_.abs(plaitc_[:,2]-plaitco0_[2])<.014*W];plaitm_=(plaitnear_.min(0)+plaitnear_.max(0))/2;plaitk_=1-.62*plaitt_**1.6;v.co.x=plaitm_[0]+(plaitco0_[0]-plaitm_[0])*plaitk_;v.co.y=plaitm_[1]+(plaitco0_[1]-plaitm_[1])*plaitk_

 plait_end()

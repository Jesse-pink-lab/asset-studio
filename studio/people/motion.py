# Recorded motion -> looping poses for our skeleton. Every bone gets a world rotation, so arms can be overridden.
import bpy,sys,json
import numpy as np
from math import *
from mathutils import Vector,Matrix,Quaternion
from pathlib import Path
root=Path(__file__).resolve().parent if '__file__' in globals() else Path('.')
ALIGN=('Arm','ForeArm','Hand','UpLeg','Leg')
def order(rig):
 out=[];st=[b for b in rig.data.bones if not b.parent]
 while st:
  b=st.pop(0);out.append(b);st+=list(b.children)
 return out
SRC={'LeftHandFinger1':'LeftFingerBase','RightHandFinger1':'RightFingerBase'}
def record(name,rig,f0=2,f1=None,step=1):
 """returns list of {bone:world quaternion}, hip positions scaled to our legs"""
 bpy.ops.import_anim.bvh(filepath=str(root/'cmu'/(name+'.bvh')),global_scale=.056,rotate_mode='QUATERNION');a=bpy.context.object
 n=int(a.animation_data.action.frame_range[1]);f1=f1 or n
 rest={};
 for b in rig.data.bones:
  s=a.data.bones.get(SRC.get(b.name,b.name))
  if not s:continue
  q=Quaternion()
  if any(b.name in('Left'+k,'Right'+k) for k in ALIGN):
   sb=s if s.length>.02 else s.parent
   q=(b.tail_local-b.head_local).rotation_difference(sb.tail_local-sb.head_local)
  rest[b.name]=(s.name,s.matrix_local.to_quaternion().inverted(),q@b.matrix_local.to_quaternion())
 leg=lambda r:(r.data.bones['LeftUpLeg'].length+r.data.bones['LeftLeg'].length);k=leg(rig)/leg(a)
 P=[];H=[]
 for f in range(f0,f1+1,step):
  bpy.context.scene.frame_set(f);P.append({b:(a.pose.bones[s].matrix.to_quaternion()@ri@tr) for b,(s,ri,tr) in rest.items()});H.append(a.pose.bones['Hips'].head*k)
 act=a.animation_data.action;bpy.data.objects.remove(a);return P,H
def heading(P):
 q=P['Hips'];return q
def cycle(P,H,lo,hi):
 """best loop: the pair of moments that look most alike"""
 K=['LeftUpLeg','LeftLeg','RightUpLeg','RightLeg','LeftArm','RightArm','LeftForeArm','RightForeArm','Spine1','Hips'];K=[k for k in K if k in P[0]]
 A=np.array([[list(p[k]) for k in K] for p in P])
 best=None
 for i in range(0,len(P)-lo,3):
  for j in range(i+lo,min(len(P),i+hi),2):
   d=(1-np.abs((A[i]*A[j]).sum(1))).sum()
   if j+2<len(P) and i+2<len(P):d+=(1-np.abs((A[i+2]*A[j+2]).sum(1))).sum()
   if best is None or d<best[0]:best=(d,i,j)
 return best
def loop(P,H,i,j,n,inplace=True):
 """n even samples of a seamless loop"""
 T=j-i;drift=(H[j]-H[i])/T;out=[]
 yaw=atan2(drift.x,-drift.y) if drift.length*T>.3 else 0;R=Quaternion((0,0,1),-yaw)
 def at(t):
  k=min(int(t),len(P)-2);u=t-k;return {b:P[k][b].slerp(P[k+1][b],u) for b in P[k]},H[k].lerp(H[k+1],u)
 for s in range(n):
  u=s/n;p,h=at(i+u*T);w=max(0,(u-.7)/.3);w=w*w*(3-2*w)
  if w>0 and i+(u-1)*T>=0:
   q,g=at(i+(u-1)*T);g=g+drift*T
   p={b:p[b].slerp(q[b],w) for b in p};h=h.lerp(g,w)
  elif w>0:
   q,g=at(i);p={b:p[b].slerp(q[b],w*.9*(u-.7)/.3) for b in p}
  h=h-(drift*(u*T) if inplace else Vector());h=h-H[i]*Vector((0,0,0)).length
  out.append(({b:R@q for b,q in p.items()},R@(h-Vector((H[i].x,H[i].y,0)))))
 return out,yaw
def apply(rig,pose,frame=None,over=None):
 q,h=pose;W={};q=dict(q)
 if over:over(q,rig)
 for b in order(rig):
  pb=rig.pose.bones[b.name];rl=b.matrix_local.to_quaternion();pw=W[b.parent.name] if b.parent else Quaternion();prl=b.parent.matrix_local.to_quaternion() if b.parent else Quaternion()
  inherit=pw@prl.inverted()@rl
  w=q.get(b.name,inherit);W[b.name]=w;pb.rotation_mode='QUATERNION';pb.rotation_quaternion=inherit.inverted()@w
  if not b.parent:pb.location=rl.inverted()@(h-b.head_local)
  else:pb.location=(0,0,0)
  if frame is not None:
   pb.keyframe_insert('rotation_quaternion',frame=frame)
   if not b.parent:pb.keyframe_insert('location',frame=frame)
def aim(rig,q,bone,d,twist=0):
 """point a bone along d (given in chest space, -Y is forward)"""
 b=rig.data.bones[bone];c=q['Spine1']@rig.data.bones['Spine1'].matrix_local.to_quaternion().inverted();d=(c@Vector(d)).normalized();r=b.matrix_local.to_quaternion()
 cur=c@(b.tail_local-b.head_local).normalized();q[bone]=Quaternion(d,radians(twist))@cur.rotation_difference(d)@c@r

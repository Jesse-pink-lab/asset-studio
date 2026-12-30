"""Outlines of hood and vest over the owner's front and side picture, cut to the collar. -> crew/look/hood_over.jpg"""
import sys; sys.path[:0]=['crew','art']
import numpy as np, cv2, fast_simplification, raster
from fit import *
f=cv2.imread('crew/look/b_front.png'); g=cv2.imread('crew/look/c_side.png')
f=cv2.resize(f,None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC); g=cv2.resize(g,None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC)
f0,g0=f.copy(),g.copy()
def turn(P,deg): a=np.radians(deg); c,s=np.cos(a),np.sin(a); return np.stack([P[:,0]*c+P[:,2]*s,P[:,1],-P[:,0]*s+P[:,2]*c],1)
AZ=float(sys.argv[1]) if len(sys.argv)>1 else 6.; XC=float(sys.argv[2]) if len(sys.argv)>2 else 575
pf=lambda P:2*np.stack([XC+turn(P,AZ)[:,0]*K,265+(TOP-P[:,1])*K],1); ps=lambda P:2*np.stack([138+(NOSE-P[:,2])*KS,262+(TOP-P[:,1])*KS],1)
def line(im,P,tri,c,w=3):
    h,ww=im.shape[:2]; tid,_=raster.depth(P[tri].astype(np.float64),np.zeros((len(tri),3)),ww,h); im[cv2.morphologyEx((tid>=0).astype(np.uint8),cv2.MORPH_GRADIENT,np.ones((w,w),np.uint8))>0]=c
for n,c in (('vest',(0,140,255)),('hood',(60,255,60))):
    d=np.load(f'crew/build/{n}_fit.npz'); v,q=fast_simplification.simplify(d['V'],d['F'],target_count=80000); v=v.astype(float); line(f,pf(v),q,c,5); line(g,ps(v),q,c,5)
ht=D["head_tri"]; ht=ht[GH["skin_exterior"][ht].all(1)]; line(f,pf(H),ht,(255,80,255),3); line(g,ps(H),ht,(255,80,255),3)
cut=lambda im,a,b,c_,d_: im[a*2:b*2,c_*2:d_*2]
r=np.hstack([cut(f0,600,1000,190,950),cut(f,600,1000,190,950)]); r2=np.hstack([cut(g0,600,1060,150,910),cut(g,600,1060,150,910)])
cv2.imwrite('crew/look/hood_over.jpg',np.vstack([r,r2]),[cv2.IMWRITE_JPEG_QUALITY,92]); print(r.shape,r2.shape)

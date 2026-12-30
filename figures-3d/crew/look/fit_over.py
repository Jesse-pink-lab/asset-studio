"""The fitted head drawn over the three sharp faces: its fine net where it is visible. usage: fit_over.py NAME -> crew/look/fit_over.jpg"""
import sys; sys.path[:0]=['crew','art']
import numpy as np, cv2, raster
from body import H as HM, GH
n=sys.argv[1]; d=np.load(f'art/fit/{n}.npz'); F=HM['triangles']; sk=GH['skin_exterior'][F].all(1); out=[]
for i in range(3):
    im=cv2.cvtColor(d['panels'][i],cv2.COLOR_RGB2BGR).copy(); p=d['pixels'][i].astype(np.float64); h,w=im.shape[:2]; f=F[sk]
    v=d['posed'][i]; tid,_=raster.depth(p[f].astype(np.float64),np.repeat(np.zeros((len(f),1)),3,1)+ (v[f][...,2]*0),w,h) if False else (None,None)
    # front faces only: orientation in the picture
    u_,w_=p[f[:,1]]-p[f[:,0]],p[f[:,2]]-p[f[:,0]]; a=u_[:,0]*w_[:,1]-u_[:,1]*w_[:,0]; s=np.sign(np.median(a[np.argsort(-np.abs(a))[:2000]])); vis=f[a*s>0] if (a*s>0).mean()>.3 else f
    lay=im.copy()
    for t in vis: cv2.polylines(lay,[np.round(p[t]*8).astype(np.int32).reshape(-1,1,2)],True,(255,255,0),1,cv2.LINE_AA,3)
    im=cv2.addWeighted(im,.72,lay,.28,0)
    for g,c in (('left_eye',(0,0,255)),('right_eye',(0,0,255)),('upper_lip',(0,255,0)),('lower_lip',(0,255,0))):
        m=np.zeros((h,w),np.uint8); q=F[GH[g][F].all(1)]
        for t in q: cv2.fillConvexPoly(m,np.round(p[t]).astype(np.int32),255)
        e=cv2.morphologyEx(m,cv2.MORPH_GRADIENT,np.ones((3,3),np.uint8))>0; im[e]=c
    out.append(cv2.resize(im,(int(w*1000/h),1000),interpolation=cv2.INTER_AREA))
cv2.imwrite('crew/look/fit_over.jpg',np.hstack(out),[cv2.IMWRITE_JPEG_QUALITY,92])
N=d['neutral']; T=HM['template_vertex_positions']
def meas(N,name):
    ex=GH['skin_exterior']; top=N[ex][:,1].max(); chin=N[GH['chin_region']][:,1].min(); k=240/(top-chin); mm=lambda y:(top-y)*k; e=[N[GH[g]].mean(0) for g in ('left_eye','right_eye')]; print(name,'head',round((top-chin)*1000,1),'| IPD',round(abs(e[0][0]-e[1][0])*k,1),'eyes from top',round(mm((e[0][1]+e[1][1])/2),1),'| ears',round(mm(N[GH['ears']][:,1].max()),1),round(mm(N[GH['ears']][:,1].min()),1),'reach',round(np.abs(N[GH['ears']][:,0]).max()*k,1),'| lips',round(mm(N[GH['upper_lip']][:,1].max()),1),round(mm(N[GH['lower_lip']][:,1].min()),1),'| nose low',round(mm(N[GH['nose_region']][:,1].min()),1),'wide',round(np.ptp(N[GH['nose_region']][:,0])*k,1),'| brow region',round(mm(N[GH['left_brow_region']][:,1].mean()),1),'| skull at 95 mm',round(np.ptp(N[ex&~GH['ears']&(np.abs(mm(N[:,1])-95)<4)][:,0])*k,1),'at 41',round(np.ptp(N[ex&(np.abs(mm(N[:,1])-41)<4)][:,0])*k,1),'deep',round(np.ptp(N[ex&(np.abs(mm(N[:,1])-95)<4)][:,2])*k,1))
meas(np.load('art/fit/rescuer.npz')['neutral'],'old '); meas(N,'new '); meas(T,'average')
print('wanted: IPD 69-70, eyes 107-109, ears 106 to 167, reach 90, brow 86-98, nose low 150-153, lips to 186, skull at 95: 152, at 41: 132')

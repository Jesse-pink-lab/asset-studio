"""How high the hood's outermost layer lies over the vest: a map in colours. -> crew/look/hood_height.jpg"""
import sys; sys.path[:0]=['crew','art']
import numpy as np, cv2, fast_simplification, trimesh
from grey import shot
import fit
from scipy.spatial import cKDTree
unit=fit.unit
src=open('crew/fit.py',encoding='utf-8').read()
a=src.index('def hood():'); b=src.index('    # The hood lies on the vest with its thick rounded folds.')
body=src[a:b].replace('def hood():','def bent(sel):')
import re
body=re.sub(r'k = \(\(c\[:, 1\] > \.12\).*?; W, f = part','k = sel(c, a); W, f = part',body,flags=re.S)
body+='\n    return W, f\n'
ns=dict(fit.__dict__); exec(body,ns)
sel=lambda c,a:((c[:,1]>.12)&(a<.27)&(c[:,2]>.06))|((c[:,1]>.36)&(a<.52))|(c[:,1]>.53)|((c[:,2]<-.25)&(c[:,1]>.36))
W,f=ns['bent'](sel); print(len(W),len(f))
np.savez('crew/build/_hood_wide.npz',W=W.astype(np.float32),f=f.astype(np.int32))
vd=np.load('crew/build/vest_fit.npz'); vv,vf=fast_simplification.simplify(vd['V'],vd['F'],target_count=300000); vm=trimesh.Trimesh(vv.astype(np.float64),vf,process=False); vn=np.asarray(vm.vertex_normals); vo=vm.vertices.view(np.ndarray)
out=(vo[:,1]>1.40)&((vn[:,1]>.15)|(vn[:,2]>.35)|(vn[:,2]<-.35)); ii=np.nonzero(out)[0]; ray=trimesh.ray.ray_pyembree.RayMeshIntersector(vm); vt=cKDTree(vo[ii]); vs=unit(vn[ii][vt.query(vo[ii],k=60)[1]].mean(1)); top=~ray.intersects_any(vo[ii]+vs*.0006,vs); ii,vs=ii[top],vs[top]
hr=trimesh.ray.ray_pyembree.RayMeshIntersector(trimesh.Trimesh(W,f,process=False)); p=vo[ii]; loc,ri,_=hr.intersects_location(p-vs*.06,vs,multiple_hits=True); t=((loc-p[ri])*vs[ri]).sum(1); ok=t<.06; h=np.full(len(p),-np.inf); np.maximum.at(h,ri[ok],t[ok])
C=np.tile([90.,90,90],(len(vo),1)); fin=np.isfinite(h)
hh=np.where(fin,h,0); col=np.zeros((len(p),3)); 
def put(m,c): col[m]=c
put(~fin,(60,60,60)); put(fin&(hh>0),(230,230,230)); put(fin&(hh<=0)&(hh>-.008),(80,220,80)); put(fin&(hh<=-.008)&(hh>-.016),(60,220,220)); put(fin&(hh<=-.016)&(hh>-.024),(40,140,250)); put(fin&(hh<=-.024),(60,60,230)); C[ii]=col
S=[shot(vv.astype(float),vf,az,el,760,C,mid=np.array([0,1.50,0]),ppm=2200) for az,el in ((0,3),(-40,14),(-90,30),(0,60))]
g=[shot(W,f,az,el,760,np.tile([215.,225,235],(len(W),1)),mid=np.array([0,1.50,0]),ppm=2200) for az,el in ((0,3),(-40,14),(-90,30),(0,60))]
cv2.imwrite('crew/look/hood_height.jpg',np.vstack([np.hstack(S),np.hstack(g)]),[cv2.IMWRITE_JPEG_QUALITY,90])

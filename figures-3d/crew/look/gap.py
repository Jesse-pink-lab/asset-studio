"""The place where the two rolls of the hood meet, from very near, in grey. -> crew/look/gap.jpg"""
import sys; sys.path[:0]=['crew','art']
import numpy as np, cv2, fast_simplification
from grey import shot
h=np.load('crew/build/hood_fit.npz'); hv,hf=h['V'].astype(float),h['F'].astype(np.int64)
v=np.load('crew/build/vest_fit.npz'); vv,vf=fast_simplification.simplify(v['V'],v['F'],target_count=300000); vv=vv.astype(float)
S=[]
for sg in (-1,1):
    c=np.array([sg*.095,1.55,.045]); k=(np.abs(hv-c)<.09).all(1); f=hf[k[hf].all(1)]; q=(np.abs(vv-c)<.09).all(1); g=vf[q[vf].all(1)]
    V=np.concatenate([hv,vv]); F=np.concatenate([f,g+len(hv)]); C=np.concatenate([np.tile([215.,225,235],(len(hv),1)),np.tile([40.,120,235],(len(vv),1))])
    S+=[shot(V,F,az*sg,el,640,C,mid=c,ppm=5600) for az,el in ((35,35),(80,25),(110,60))]
cv2.imwrite('crew/look/gap.jpg',np.vstack([np.hstack(S[:3]),np.hstack(S[3:])]),[cv2.IMWRITE_JPEG_QUALITY,90])

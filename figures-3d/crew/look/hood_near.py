"""The hood on the vest in grey, from near. python crew/look/hood_near.py -> crew/look/hood_near.jpg"""
import sys; sys.path[:0]=['crew','art']
import numpy as np, cv2, fast_simplification
from grey import shot
import preview
h=np.load('crew/build/hood_fit.npz'); v=preview.mid('vest',110000,'p'); hv,hf=fast_simplification.simplify(h['V'],h['F'],target_count=200000); V=np.concatenate([hv.astype(float),v[0]]); F=np.concatenate([hf,v[1]+len(hv)]); C=np.concatenate([np.tile([215.,225,235],(len(hv),1)),np.tile([40.,120,235],(len(v[0]),1))])
S=[shot(V,F,az,el,760,C,mid=np.array([0,1.50,0]),ppm=2200) for az,el in ((0,3),(-40,14),(-90,8),(-65,30),(60,25),(-130,20))]
cv2.imwrite('crew/look/hood_near.jpg',np.vstack([np.hstack(S[:3]),np.hstack(S[3:])]),[cv2.IMWRITE_JPEG_QUALITY,90])

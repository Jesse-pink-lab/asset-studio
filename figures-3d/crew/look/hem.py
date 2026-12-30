import sys; sys.path[:0]=['crew','art']
import numpy as np, cv2, fast_simplification
from grey import shot
import preview
def low(p,n): d=np.load(p); a,b=fast_simplification.simplify(d['V'],d['F'],target_count=n); return a.astype(float),b
sl,sr,h=low('crew/build/sleeveL_p.npz',90000),low('crew/build/sleeveR_p.npz',90000),low('crew/build/hood_fit.npz',200000); v=preview.mid('vest',110000,'p')
def pic(parts,az,el,mid,ppm=1900,n=640):
    V=np.concatenate([p[0] for p,_ in parts]); o=np.cumsum([0]+[len(p[0]) for p,_ in parts]); F=np.concatenate([p[1]+q for (p,_),q in zip(parts,o)]); C=np.concatenate([np.tile(np.array(c,float),(len(p[0]),1)) for p,c in parts]); return shot(V,F,az,el,n,C,mid=np.array(mid),ppm=ppm)
oat,ora=(215,225,235),(40,120,235); A=[(sr,oat),(sl,oat),(v,ora),(h,oat)]
cv2.imwrite('crew/look/hem.jpg',np.vstack([np.hstack([pic(A,-140,10,[-.17,1.40,0]),pic([(sr,oat),(v,ora)],-60,-35,[-.17,1.36,0]),pic([(sr,oat)],100,-15,[-.17,1.36,0])]),np.hstack([pic(A,-35,25,[-.02,1.50,.03]),pic(A,35,25,[.02,1.50,.03]),pic(A,0,5,[0,1.47,.05])])]),[cv2.IMWRITE_JPEG_QUALITY,90])

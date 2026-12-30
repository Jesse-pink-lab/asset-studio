import sys; sys.path[:0]=['art','crew']
import numpy as np, cv2
from body import H, GH
import man; from grey import shot
d,s=man.load(); Q=d["head"].astype(np.float64)*s; F=d["head_tri"]; sk=GH["skin_exterior"]|GH["eyes"]; f=F[sk[F].all(1)]; hh=Q[sk]; a=[]
mid=np.array([0,hh[:,1].max()-.15,hh[:,2].mean()]); a.append(np.hstack([shot(Q,f,az,el,620,mid=mid,ppm=620/.36) for az,el in ((0,0),(45,0),(90,0),(150,10))]))
cv2.imwrite("crew/look/neck.jpg", np.vstack(a))

"""How the rest of the hoodie sculpt runs under the vest at the shoulder. -> crew/look/sleeve_wide.jpg"""
import sys; sys.path[:0]=['crew','art']
import numpy as np, cv2, fast_simplification
from grey import shot
import fit, preview
src=open('crew/fit.py',encoding='utf-8').read(); a=src.index('def hoodie():'); b=src.index('    # Of this sculpt he wears the sleeves'); body=src[a:b].replace('def hoodie():','def bent():')+'\n    return W, F, c\n'; ns=dict(fit.__dict__); exec(body,ns); W,F,c=ns['bent'](); np.savez('crew/build/_hoodie_bent.npz',W=W.astype(np.float32),F=F.astype(np.int32),c=c.astype(np.float32))
k=(c[:,0]>.12)&(c[:,1]<.70)&(c[:,1]>-.1); f=F[k]; u=np.unique(f); r=np.full(len(W),-1); r[u]=np.arange(len(u)); hv,hf=fast_simplification.simplify(W[u].astype(np.float32),r[f].astype(np.int32),target_count=150000)
v=preview.mid('vest',110000,'p'); s=preview.mid('sleeveL',40000,'p')
def pic(parts,az,el): 
    V=np.concatenate([p[0].astype(float) for p in parts]); o=np.cumsum([0]+[len(p[0]) for p in parts]); Fq=np.concatenate([p[1]+q for p,q in zip(parts,o)]); C=np.concatenate([np.tile(np.array(p[2],float),(len(p[0]),1)) for p in parts]); return shot(V,Fq,az,el,700,C,mid=np.array([.17,1.45,0]),ppm=2000)
oat,ora,grn=(215,225,235),(40,120,235),(120,220,120)
views=((60,35),(90,20),(140,30))
top=[pic([(s[0],s[1],oat),(v[0],v[1],ora)],*q) for q in views]; mid=[pic([(hv,hf,grn),(v[0],v[1],ora)],*q) for q in views]; low=[pic([(hv,hf,grn),(s[0]*1.0,s[1],oat)],*q) for q in views]
cv2.imwrite('crew/look/sleeve_wide.jpg',np.vstack([np.hstack(top),np.hstack(mid),np.hstack(low)]),[cv2.IMWRITE_JPEG_QUALITY,90])

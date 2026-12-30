"""How thick the brows are: dark band between lid and forehead, column by column, picture against ours (same camera; units: millimetres)."""
import cv2, numpy as np, sys
MM=.1805
def ours(p):
    big=cv2.imread(p); K=big.shape[1]/1120; return cv2.resize(big[int(250*K):int(770*K), int(380*K):int(770*K)], (1086,1448), interpolation=cv2.INTER_CUBIC)
def band(im, x0, x1, top, bot):
    g=cv2.cvtColor(cv2.GaussianBlur(im,(0,0),2.2),cv2.COLOR_BGR2GRAY).astype(float); out=[]
    for x in np.linspace(x0,x1,15).astype(int):
        c=g[top:bot,x-3:x+4].mean(1); skin=np.percentile(c,88); dark=c.min(); t=dark+(skin-dark)*.42; k=np.nonzero(c<t)[0]
        # the longest dark run
        if len(k)==0: out.append((x,0,0,0,0)); continue
        runs=np.split(k,np.nonzero(np.diff(k)>3)[0]+1); r=max(runs,key=len); out.append((x,top+r[0],top+r[-1],(r[-1]-r[0]+1)*MM,dark))
    return np.array(out)
ims={'picture':cv2.imread('refs/true_face_front.png'),'ours':ours(sys.argv[1] if len(sys.argv)>1 else 'build/_big_front.png')}
R={}
for n,im in ims.items():
    for side,(a,b) in dict(left=(250,480),right=(618,850)).items():
        q=band(im,a,b,470,600); R[n,side]=q; print(f"{n:8s} {side:5s} thick mm",' '.join(f"{v:4.1f}" for v in q[:,3]),' mean',round(q[2:-2,3].mean(),2),' darkest',round(q[:,4].mean()))
for s in ('left','right'): print(s,'top edge ours minus picture, mm (minus = higher):',' '.join(f"{v:4.1f}" for v in (R['ours',s][:,1]-R['picture',s][:,1])*MM),'| lower edge',' '.join(f"{v:4.1f}" for v in (R['ours',s][:,2]-R['picture',s][:,2])*MM))
a,b=[im[440:760,200:900] for im in ims.values()]; cv2.imwrite('look/_brow.jpg',cv2.resize(np.vstack([a,b]),None,fx=1.6,fy=1.6,interpolation=cv2.INTER_CUBIC),[cv2.IMWRITE_JPEG_QUALITY,93])

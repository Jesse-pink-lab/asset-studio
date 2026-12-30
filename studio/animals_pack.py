"""python -I studio/animals_pack.py ox sheep ...   crops what animals.py drew and writes animal-<name>.json like a person's"""
import json,sys,numpy as np
from pathlib import Path
from PIL import Image,ImageFilter
for who in sys.argv[1:]:
    d=Path(__file__).resolve().parents[1]/f'output/animal-{who}/out';m=json.loads((d/'raw.json').read_text());A=np.asarray(Image.open(d/'raw.png').convert('RGBA'));D=np.asarray(Image.open(d/'raw-dark.png').convert('RGBA').getchannel('A').filter(ImageFilter.GaussianBlur(1.1)));C=m['cell'];DW,DH,DC,DX,DU=m['dark'];cut=[];dark=[]
    def box(a,t):y=np.where((a>t).any(1))[0];x=np.where((a>t).any(0))[0];return x[0],y[0],x[-1]+1,y[-1]+1
    for i in range(len(m['jobs'])):
        f=A[i//m['cols']*C:(i//m['cols']+1)*C,i%m['cols']*C:(i%m['cols']+1)*C];x0,y0,x1,y1=box(f[...,3],2);assert x0 and y0 and x1<C and y1<C,('touches its frame',i);cut.append((f[y0:y1,x0:x1],int(x0-C//2),int(y0-(C-m['foot']))))
        g=D[i//DC*DH:(i//DC+1)*DH,i%DC*DW:(i%DC+1)*DW];x0,y0,x1,y1=box(g,6);dark.append((g[y0:y1,x0:x1],int(x0-DX),int(y0-DU)))
    def lay(L,W):
        x=y=h=0;pos={}
        for i in sorted(range(len(L)),key=lambda i:-L[i][0].shape[0]):
            q=L[i][0]
            if x+q.shape[1]+2>W:x=0;y+=h+2;h=0
            pos[i]=(x,y);x+=q.shape[1]+2;h=max(h,q.shape[0])
        S=np.zeros((y+h+2,W,*L[0][0].shape[2:]),'u1')
        for i,(q,_,_) in enumerate(L):a,b=pos[i];S[b:b+q.shape[0],a:a+q.shape[1]]=q
        return S,pos
    S,p=lay(cut,4096);K,q=lay(dark,2048);Image.fromarray(S).save(d/f'animal-{who}.webp',quality=90);Image.fromarray(K).save(d/f'animal-{who}-shadow.webp',quality=70);anim={};i=0
    for c,v in m['clips'].items():
        n=v['n'];r=range(i,i+8*n);i+=8*n;anim[c]={'frames':n,'dirs':list(range(8)),'seconds':round(v['seconds'],3),'stride':round(v['stride'],4),'times':None,'pics':[[int(t) for t in(*p[a],cut[a][0].shape[1],cut[a][0].shape[0],cut[a][1],cut[a][2])] for a in r],'shade':[[int(t) for t in(*q[a],dark[a][0].shape[1],dark[a][0].shape[0],dark[a][1],dark[a][2])] for a in r]}
    (d/f'animal-{who}.json').write_text(json.dumps({'image':f'animal-{who}.webp','px':m['px'],'w':4096,'h':S.shape[0],'shadow':{'image':f'animal-{who}-shadow.webp','scale':2},'anim':anim}))
    (d/'rights.json').write_text(json.dumps({'may_be_in_a_sold_game':True,'may_be_sold_as_an_asset':True,'condition':'keep this credit','sources':[{'part':'model, rig, movement','source':'vinish.dev, https://vinish.dev/free-3d-models/farm-animals','licence':'CC BY 4.0; changed: size, coat, drawn as pictures'}]},indent=1));print(who,len(cut),'pictures',S.shape)

"""Shows a finished figure moving, with its shadow, as a small film (GIF) you can open in any browser.

  python studio/show.py labourer hammer                       all eight directions
  python studio/show.py labourer hammer --dye woad            tunic in another colour (linen madder woad ochre moss grey brown rust)
  python studio/show.py labourer hammer --zoom 2
"""
import json,sys
from pathlib import Path
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[1];A=sys.argv[1:];opt=lambda k,d:A[A.index(k)+1] if k in A else d
DYE={'linen':(.70,.63,.51),'madder':(.43,.19,.14),'woad':(.25,.31,.38),'ochre':(.55,.42,.23),'moss':(.32,.34,.21),'grey':(.38,.36,.33),'brown':(.33,.25,.18),'rust':(.46,.28,.18)}
if len(A)<1 or A[0].startswith('--'):sys.exit(__doc__)
who=A[0];D=ROOT/'output'/who/'out';F=D/f'{who}.json'
if not F.exists():sys.exit(f'{who} is not made yet. First: python studio/make.py {who}')
j=json.loads(F.read_text());clip=A[1] if len(A)>1 and not A[1].startswith('--') else next(iter(j['anim']))
if clip not in j['anim']:sys.exit(f'{who} has: '+', '.join(j['anim']))
a=j['anim'][clip];n=a['frames'];im=Image.open(D/j['image']).convert('RGBA');sh=Image.open(D/j['shadow']['image']).convert('L');dye=DYE.get(opt('--dye',''));zoom=float(opt('--zoom','1'))
if dye and j.get('mask'):
    c=np.asarray(im).astype('f4')/255;m=np.asarray(Image.open(D/j['mask']).convert('RGB').resize(im.size,Image.BILINEAR)).astype('f4')[...,0]/255;L=c[...,:3]@np.array([.3,.59,.11],'f4');k=float(np.median(L[m>.8]));new=np.clip(np.array(dye,'f4')*(L[...,None]/k)**.9,0,1);c[...,:3]=c[...,:3]*(1-m[...,None])+new*m[...,None];im=Image.fromarray((c*255).astype('u1'))
B=[(p[4],p[5],p[4]+p[2],p[5]+p[3]) for p in a['pics']]+[(2*p[4],2*p[5],2*(p[4]+p[2]),2*(p[5]+p[3])) for p in a['shade']];x0,y0,x1,y1=min(b[0] for b in B)-6,min(b[1] for b in B)-6,max(b[2] for b in B)+6,max(b[3] for b in B)+6;W,H=x1-x0,y1-y0;N=4;dirs=len(a['dirs']);R=[]
for f in range(n):
    o=Image.new('RGBA',(W*min(N,dirs),H*-(-dirs//N)),(104,118,68,255))
    for d in range(dirs):
        cx,cy=d%N*W-x0,d//N*H-y0;x,y,w,h,dx,dy=a['shade'][d*n+f];s=sh.crop((x,y,x+w,y+h)).resize((2*w,2*h),Image.BILINEAR);q=Image.new('RGBA',s.size,(13,18,26,255));q.putalpha(s.point(lambda v:int(v*.55)));o.alpha_composite(q,(cx+2*dx,cy+2*dy))
        x,y,w,h,dx,dy=a['pics'][d*n+f];o.alpha_composite(im.crop((x,y,x+w,y+h)),(cx+dx,cy+dy))
    R.append(o.convert('RGB').resize((round(o.width*zoom),round(o.height*zoom)),Image.LANCZOS))
T=a['times'] or [i*a['seconds']/n for i in range(n)];ms=[max(20,round(1000*((T[i+1] if i+1<n else a['seconds'])-T[i]))) for i in range(n)]
out=D/f'{who}-{clip}{"-"+opt("--dye","") if dye else ""}.gif';R[0].save(out,save_all=True,append_images=R[1:],duration=ms,loop=0,optimize=False);print(out)

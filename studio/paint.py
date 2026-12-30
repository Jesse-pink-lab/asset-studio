"""Lets ChatGPT's image model paint a finished person, then wraps the painting round the figure.

  python studio/paint.py woman-basket              makes the two views; LOOK at them
  python studio/paint.py woman-basket --checked    says you looked: fully dressed, nothing broken
  python studio/paint.py woman-basket --go         sends them, fits what comes back
  python studio/paint.py woman-basket --go --redo --heads   only the heads again
  python studio/make.py woman-basket               makes the pictures again, painted

The recipe's "look" says what the person should look like. The painter gets a front and a back view of
the standing figure and may not move its outline. Nothing but these two views and the prompt is sent.
"""
import json,re,shutil,subprocess,sys,tempfile,time
from pathlib import Path
import cv2,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent));import make as M
W,H=768,1024
SIDE=('front','left','back','right')
HEADS=("Use your image generation tool to make exactly one image, then stop. Do not write code, edit files or explain.\n\n"
 "The first attached picture shows the head of one 3D figure from four sides: top left front, top right its left side, bottom left back, bottom right its right side. The second picture is the finished painting of the whole person: same face, same age, same hair colour, same headwear. "
 "Paint over the first picture to turn it into a finished, realistic portrait study, square, same framing, all four views in the same places. "
 "Keep every outline, the size, the place and the line of eyes, nose, mouth and ears EXACTLY as they are in the first picture: the painting is wrapped back round the 3D head, so nothing may move, grow or stick out. "
 "Plain flat light grey background. Even, soft, shadowless light. An individual, believable face, right for the age given: living eyes with clear iris and lids, eyebrows, natural lips, pores, small wrinkles, sunburn, colour changes; hair as fine soft strands in its true colour. All four views are the same person. No text.\n\nThe person: ")
PROMPT=("Use your image generation tool to make exactly one image, then stop. Do not write code, edit files or explain.\n\n"
 "The attached picture shows one 3D figure twice, from the front (left) and from the back (right), both seen a little from above. Paint over it to turn it into finished, realistic character art, landscape 3:2, same framing. "
 "Keep every outline, the pose, the size and the place of both figures EXACTLY as they are: the painting is wrapped back round the 3D figure, so nothing may move, grow or stick out. "
 "Plain flat light grey background, no ground, no shadow. Even, soft, shadowless light, because the game adds its own light. Painted detail only: a believable individual face with clear living eyes, right for the age given, skin with colour variation, hair painted as many soft strands in its true colour also on top of the head, "
 "cloth with weave, seams, stitching, soft folds, wear, dust at the hem, slightly uneven plant dye; leather with creases and stitching. Rich but natural colours that read well when the figure is tiny. Front and back are the same person in the same clothes. No text.\n\nThe person: ")
def views(name):
    work=M.OUT/name;(work/'paint').mkdir(exist_ok=True);rc=json.loads((work/'recipe.json').read_text(encoding='utf8'));M.blender('views.py',work,rc['clips'][0],log=work/'views.log');P=work/'paint';out=[]
    for n in('front','back'):
        a=cv2.imread(str(P/f'{n}.png'),-1).astype('f4')/255;al=a[...,3:];im=a[...,:3]*al+.80*(1-al);x=(1024-W)//2;out.append(im[:,x:x+W])
    cv2.imwrite(str(P/'to-paint.png'),(np.hstack(out)*255).astype('u1'))
    q=[]
    for n in SIDE:a=cv2.imread(str(P/f'head-{n}.png'),-1).astype('f4')/255;q.append(a[...,:3]*a[...,3:]+.80*(1-a[...,3:]))
    cv2.imwrite(str(P/'head-to-paint.png'),(np.vstack([np.hstack([q[0],q[1]]),np.hstack([q[2],q[3]])])*255).astype('u1'));return work,rc
def ask(P,look,D,head=False):
    t0=time.time();exe=shutil.which('codex.cmd') or shutil.which('codex') or sys.exit('Painting needs the program codex (OpenAI), signed in: https://github.com/openai/codex')
    run=subprocess.run([exe,'exec','--skip-git-repo-check','--json','-i',str(P/('head-to-paint.png' if head else 'to-paint.png'))]+(['-i',str(D/'painting.png')] if head else [])+['-'],input=(HEADS if head else PROMPT)+look,text=True,encoding='utf-8',errors='replace',capture_output=True,cwd=tempfile.mkdtemp(prefix='paint_'),timeout=600)
    m=re.search(r'"thread_id"\s*:\s*"([0-9a-f-]+)"',run.stdout);d=Path.home()/'.codex/generated_images'/(m.group(1) if m else 'none');new=sorted(d.glob('*.png'),key=lambda p:p.stat().st_mtime) if d.exists() else []
    if not new:sys.exit('No picture came back: '+(run.stdout+run.stderr)[-500:])
    shutil.copyfile(new[-1],D/('head-painting.png' if head else 'painting.png'));print(f'painted in {time.time()-t0:.0f} s',flush=True)
def box(m):ys,xs=np.where(m);return np.percentile(xs,.2),np.percentile(xs,99.8),np.percentile(ys,.1),np.percentile(ys,99.9)
def spread(im,good):
    _,lab=cv2.distanceTransformWithLabels(1-good,cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL);ys,xs=np.where(good>0);tab=np.zeros((lab.max()+1,3),'u1');tab[lab[ys,xs]]=im[ys,xs];out=tab[lab]
    soft=cv2.GaussianBlur(out,(0,0),5);far=cv2.distanceTransform(1-good,cv2.DIST_L2,5)[...,None];return np.where(far>6,soft,out)
NOTE={};FRONT={}
def dyed(im,hue,to,sat=1.,val=1.):
    """another plant in the dye bath: only the colours between the two hues change, folds and dirt stay"""
    q=cv2.cvtColor(im.astype('f4')/255,cv2.COLOR_BGR2HSV);h=q[...,0];w=np.clip((h-hue[0]+8)/8,0,1)*np.clip((hue[1]+8-h)/8,0,1);m=(hue[0]+hue[1])/2;n=q.copy();n[...,0]=to+(h-m)*.35;n[...,1]=np.clip(q[...,1]*sat,0,1);n[...,2]=np.clip(q[...,2]*val,0,1);A,B=[cv2.cvtColor(k,cv2.COLOR_HSV2BGR) for k in(q,n)];return (np.clip(A+(B-A)*w[...,None],0,1)*255).astype('u1')
def note(D,**k):
    f=D/'fit.json';q=json.loads(f.read_text()) if f.exists() else {};q.update(k);f.write_text(json.dumps(q))
def lines(im):
    g=cv2.GaussianBlur(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY).astype('f4'),(0,0),1.6);m=np.hypot(cv2.Sobel(g,cv2.CV_32F,1,0),cv2.Sobel(g,cv2.CV_32F,0,1));return np.minimum(m/(np.percentile(m,97)+1e-3),1)
def snug(im,ref,al,m):
    """moves the painted head until eyes, nose and mouth lie exactly on those of the figure"""
    ys,xs=np.where(m)
    if len(ys)<400:return im,0.
    y0,y1,x0,x1=max(0,ys.min()-14),min(H,ys.max()+15),max(0,xs.min()-14),min(W,xs.max()+15);a,b=[lines(cv2.resize(k[y0:y1,x0:x1],None,fx=4,fy=4,interpolation=cv2.INTER_CUBIC)) for k in(ref,im)];mk=(cv2.resize(m[y0:y1,x0:x1].astype('u1'),(a.shape[1],a.shape[0]))*255);best=(-1,None)
    for dy in(-28,-14,0,14,28):
        for dx in(-12,0,12):
            T=np.float32([[1,0,dx],[0,1,dy]])
            try:cc,T=cv2.findTransformECC(a,b,T,cv2.MOTION_AFFINE,(3,80,1e-5),mk,5)
            except cv2.error:continue
            if cc>best[0] and .82<T[0,0]<1.2 and .82<T[1,1]<1.2 and abs(T[0,1])<.12 and abs(T[1,0])<.12:best=(cc,T)
    if best[1] is None or best[0]<.25:return im,best[0]
    T=best[1].copy();T[:,2]/=4;T[0,2]+=x0-T[0,0]*x0-T[0,1]*y0;T[1,2]+=y0-T[1,0]*x0-T[1,1]*y0;w=cv2.warpAffine(im,T,(W,H),flags=cv2.INTER_CUBIC|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE);s=cv2.GaussianBlur(cv2.dilate(m.astype('f4'),np.ones((9,9))),(0,0),4)[...,None];return (im*(1-s)+w*s).astype('u1'),best[0]
def fit(P,look):
    """lays the painting exactly on the figure's outline, then gives every piece of clothing its own layer"""
    D=P/look;big=cv2.resize(cv2.imread(str(D/'painting.png')),(W*2,H),interpolation=cv2.INTER_AREA);x=(1024-W)//2
    for i,n in enumerate(('front','back')):
        im=big[:,i*W:(i+1)*W];al=cv2.imread(str(P/f'{n}.png'),-1)[...,3][:,x:x+W]>128
        bg=np.median(np.concatenate([im[:40].reshape(-1,3),im[:,:12].reshape(-1,3)]),0);d=np.abs(im.astype('f4')-bg).max(2);mk=(d>22).astype('u1');mk=cv2.morphologyEx(cv2.morphologyEx(mk,cv2.MORPH_OPEN,np.ones((3,3),'u1')),cv2.MORPH_CLOSE,np.ones((13,13),'u1'))
        nl,lb,st,_=cv2.connectedComponentsWithStats(mk);mk=lb==1+st[1:,4].argmax();a,b=box(mk),box(al);sx,sy=(b[1]-b[0])/(a[1]-a[0]),(b[3]-b[2])/(a[3]-a[2]);T=np.float32([[sx,0,b[0]-a[0]*sx],[0,sy,b[2]-a[2]*sy]])
        im=cv2.warpAffine(im,T,(W,H),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE);mk=cv2.warpAffine(mk.astype('u1'),T,(W,H))>0;iou=(mk&al).sum()/(mk|al).sum();print(look,n,f'fits the outline {iou:.1%}',flush=True);note(D,outline_fit_percent=min(round(100*float(iou),1),NOTE.get((str(D),'o'),100.)));NOTE[str(D),'o']=round(100*float(iou),1)
        if iou<.94:sys.exit('The painter moved the figure: paint again (--go).')
        ref=cv2.imread(str(P/f'{n}.png'),-1);ref=(ref[...,:3]*(ref[...,3:]/255.)+204*(1-ref[...,3:]/255.)).astype('u1')[:,x:x+W]
        if n=='front':
            face=cv2.imread(str(P/f'mask-{n}-Skin.png'),-1)[...,3][:,x:x+W]>200;ty=np.where(al.any(1))[0].min();cx=int((np.where(al[ty:ty+60].any(0))[0].min()+np.where(al[ty:ty+60].any(0))[0].max())/2);face[ty+190:]=0;face[:,:max(0,cx-70)]=0;face[:,cx+70:]=0;im,cc=snug(im,ref,al,face);print(f'   face lines agree {cc:.2f}',flush=True)
        for f in sorted(P.glob(f'mask-{n}-*.png')):
            m=cv2.imread(str(f),-1)[...,3][:,x:x+W]>200;good=cv2.erode((m&mk).astype('u1'),np.ones((7,7),'u1'))
            for g in P.glob(f'mask-{n}-*.png'):      # the painter's edges wander a little: stay clear of whatever lies on top
                if g!=f and f.stem.split('-',2)[2]=='Tunic' and g.stem.split('-',2)[2] in('veil','hood','Cape','Hair'):good[cv2.dilate((cv2.imread(str(g),-1)[...,3][:,x:x+W]>60).astype('u1'),np.ones((9,9) if g.stem.endswith('-Cape') else (27,27),'u1'))>0]=0
            if f.stem.endswith('-Tunic'):              # and leave out what still has the colour of the veil or hood next to it
                for g in [P/f'mask-{n}-{k}.png' for k in('veil','hood','Cape')]:
                    if not g.exists():continue
                    gm=cv2.imread(str(g),-1)[...,3][:,x:x+W]>200
                    if gm.sum()<200:continue
                    lab=cv2.cvtColor(im,cv2.COLOR_BGR2LAB).astype('f4');core=cv2.erode(gm.astype('u1'),np.ones((15,15)))>0;c1=np.median(lab[core if core.sum()>50 else gm],0);far=(good>0)&~(cv2.dilate(gm.astype('u1'),np.ones((161,161)))>0);c2=np.median(lab[far if far.sum()>200 else good>0],0);cape=g.stem.endswith('-Cape');c2=FRONT.setdefault('cloth',c2) if cape else c2;near=cv2.dilate(gm.astype('u1'),np.ones((61,61) if cape else (161,161)))>0;bad=near&(np.linalg.norm(lab-c1,axis=2)<np.linalg.norm(lab-c2,axis=2)*1.15);bad&=(np.linalg.norm((lab-c1)[...,1:],axis=2)<(14 if cape else 8)) if cape or g.stem.endswith('-veil') else True;yy=np.where(cv2.imread(str(P/'mask-front-Tunic.png'),-1)[...,3].max(1)>200)[0];top=np.zeros_like(bad);top[:yy.min()+int(.17*(yy.max()-yy.min()))]=cape;bad|=top&(np.linalg.norm((lab-c2)[...,1:],axis=2)>9);good[cv2.dilate(bad.astype('u1'),np.ones((9,9)))>0]=0
            t=P/f'mask-{n}-Tunic.png'                 # bare skin takes no colour from a sleeve's edge
            if f.stem.endswith('-Skin') and t.exists():good[cv2.dilate((cv2.imread(str(t),-1)[...,3][:,x:x+W]>60).astype('u1'),np.ones((21,21),'u1'))>0]=0
            if f.stem.endswith('-Tunic'):          # nor is the background seen beside a wrist a piece of the sleeve
                sk_=P/f'mask-{n}-Skin.png'
                if sk_.exists() and not any((P/f'mask-{n}-{k}.png').exists() for k in('veil','hood','Cape')):                   # nor the painted skin above a neckline that the painter drew a little too low
                    ln_=cv2.cvtColor(im,cv2.COLOR_BGR2LAB).astype('f4');yn=np.where(m.any(1))[0];y0,y1=yn.min(),yn.max();xs_=np.where(m[y0:y0+12].any(0))[0];xc=int((xs_.min()+xs_.max())/2);zone=np.zeros_like(m);zone[y0:y0+int(.13*(y1-y0)),max(0,xc-75):xc+75]=True
                    sm=cv2.imread(str(sk_),-1)[...,3][:,x:x+W]>200;nk=sm.copy();nk[y0+10:]=False;nk[:max(0,y0-45)]=False;nk[:,:max(0,xc-60)]=False;nk[:,xc+60:]=False;low=m&(np.arange(H)[:,None]>y0+.2*(y1-y0))
                    if nk.sum()>60 and low.sum()>200:
                        cs,cg=np.median(ln_[nk],0),np.median(ln_[low],0);wt=np.float32([.45,1,1]);ds,dg=np.linalg.norm((ln_-cs)*wt,axis=2),np.linalg.norm((ln_-cg)*wt,axis=2);skin_=(zone&m&(ds<.95*dg)&(ds<32)).astype('u1');skin_=cv2.morphologyEx(skin_,cv2.MORPH_OPEN,np.ones((3,3),'u1'));low_=np.where(skin_.any(0),H-1-skin_[::-1].argmax(0),-1);low_=cv2.dilate(low_.astype('f4')[None],np.ones((1,5)))[0];skin_=(zone&m&(np.arange(H)[:,None]<=low_[None])).astype('u1')      # and all that lies above it
                        if skin_.sum():print(f'   {n}: {int(skin_.sum())} points of painted skin taken off the neckline',flush=True);good[cv2.dilate(skin_,np.ones((7,7),'u1'))>0]=0
                lb_=cv2.cvtColor(im,cv2.COLOR_BGR2LAB).astype('f4');bg_=cv2.cvtColor(np.uint8([[bg]]),cv2.COLOR_BGR2LAB).astype('f4')[0,0];hand=cv2.dilate((cv2.imread(str(P/f'mask-{n}-Skin.png'),-1)[...,3][:,x:x+W]>200).astype('u1'),np.ones((45,45),'u1'))>0;good[cv2.dilate((hand&(np.linalg.norm(lb_-bg_,axis=2)<16)).astype('u1'),np.ones((5,5),'u1'))>0]=0
            if f.stem.endswith('-Skin'):           # the background between two fingers is not skin
                lb_=cv2.cvtColor(im,cv2.COLOR_BGR2LAB).astype('f4');bg_=cv2.cvtColor(np.uint8([[bg]]),cv2.COLOR_BGR2LAB).astype('f4')[0,0];good[cv2.dilate((np.linalg.norm(lb_-bg_,axis=2)<26).astype('u1'),np.ones((3,3),'u1'))>0]=0
            bo=P/f'mask-{n}-Boots.png'                # a painted boot shaft above a lower shoe is not a sock
            if f.stem.endswith('-Skin') and bo.exists():
                bm=cv2.imread(str(bo),-1)[...,3][:,x:x+W]>200
                if bm.sum()>200:
                    lab=cv2.cvtColor(im,cv2.COLOR_BGR2LAB).astype('f4');ys=np.where(bm.any(1))[0].min();legs=(good>0)&(np.arange(H)[:,None]>ys-170)&(np.arange(H)[:,None]<ys-95)
                    if legs.sum()<=80:                    # a long dress leaves only a strip of leg: compare with that
                        legs=(good>0)&(np.arange(H)[:,None]>ys-130)&(np.arange(H)[:,None]<ys-60)
                        if legs.sum()>80:c2=np.median(lab[legs],0);good[(np.arange(H)[:,None]>ys-60)&(np.linalg.norm(lab-c2,axis=2)>20)]=0
                        legs=np.zeros_like(legs)
                    if legs.sum()>80:c2=np.median(lab[legs],0);low_=np.arange(H)[:,None]>ys-95;good[low_&((np.linalg.norm(lab-c2,axis=2)>20)|(np.linalg.norm((lab-c2)[...,1:],axis=2)>9))]=0          # the shoe's colour creeps up the shin
            if good.sum()<60:continue
            kd=f.stem.split('-',2)[2]
            if n=='front':FRONT[kd]=(im,good)
            elif kd=='Tunic' and good.sum()<.5*FRONT[kd][1].sum():        # a cape hides the back from the painter: the cloth of the front goes on behind
                fi,fg=FRONT[kd][0][:,::-1],FRONT[kd][1][:,::-1];im=np.where(good[...,None]>0,im,fi);good=((good>0)|(fg>0)).astype('u1')
            full=spread(im,good);o=np.zeros((1024,1024,3),'u1');o[:,x:x+W]=full;o[:,:x]=full[:,:1];o[:,x+W:]=full[:,-1:];dye=json.loads((M.REC/f'{P.parent.name}.json').read_text(encoding='utf8')).get('dye',{}).get(kd);o=dyed(o,**dye) if dye and look=='base' else o;cv2.imwrite(str(D/f'{n}-{f.stem.split("-",2)[2]}.png'),o)
def fit_head(P,look):
    """lines up each of the four head views with the figure, by the lines of the face"""
    D=P/look;big=cv2.resize(cv2.imread(str(D/'head-painting.png')),(1536,1536),interpolation=cv2.INTER_AREA);ccs=[]
    for i,n in enumerate(SIDE):
        im=big[(i//2)*768:(i//2+1)*768,(i%2)*768:(i%2+1)*768].copy();r=cv2.imread(str(P/f'head-{n}.png'),-1);al=r[...,3]>128;ref=(r[...,:3]*(r[...,3:]/255.)+204*(1-r[...,3:]/255.)).astype('u1');m=cv2.imread(str(P/f'headmask-{n}.png'),-1)[...,3]>200
        A,B=[lines(cv2.resize(k,(384,384),interpolation=cv2.INTER_AREA)) for k in(ref,im)];mk=cv2.resize(cv2.dilate(al.astype('u1'),np.ones((25,25))),(384,384),interpolation=cv2.INTER_NEAREST)*255;best=(-1,None)
        for sc in(.94,1.,1.06):
            for dy in(-14,0,14):
                T=np.float32([[sc,0,192*(1-sc)],[0,sc,192*(1-sc)+dy]])
                try:cc,T=cv2.findTransformECC(A,B,T,cv2.MOTION_AFFINE,(3,90,1e-5),mk,7)
                except cv2.error:continue
                if cc>best[0] and .8<T[0,0]<1.25 and .8<T[1,1]<1.25 and abs(T[0,1])<.12 and abs(T[1,0])<.12:best=(cc,T)
        ccs.append(round(float(best[0]),2))
        if best[1] is not None and best[0]>.3:T=best[1].copy();T[:,2]*=2;im=cv2.warpAffine(im,T,(768,768),flags=cv2.INTER_CUBIC|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE)
        bg=np.median(im[:20].reshape(-1,3),0);good=(cv2.erode(m.astype('u1'),np.ones((5,5)))>0)&(np.abs(im.astype('f4')-bg).max(2)>14);cv2.imwrite(str(D/f'face-{n}.png'),spread(im,good.astype('u1')) if good.sum()>200 else im)
    note(D,face_fit=ccs[0],face_sides=min(ccs[1],ccs[3]))
    print(look,'head lines agree',dict(zip(SIDE,ccs)),flush=True);return min(ccs[0],1)
def looks(name):
    rc=json.loads((M.REC/f'{name}.json').read_text(encoding='utf8'));return {'base':rc.get('look') or rc['about'],**{k:v['look'] for k,v in rc.get('colours',{}).items() if v.get('look')}}
if __name__=='__main__':
    from concurrent.futures import ThreadPoolExecutor
    for name in [a for a in sys.argv[1:] if not a.startswith('--')]:
        P=M.OUT/name/'paint';L=looks(name)
        if '--fit' in sys.argv:[(fit(P,k),fit_head(P,k) if (P/k/'head-painting.png').exists() else 0) for k in L if (P/k/'painting.png').exists()]
        elif '--go' in sys.argv:
            ok=P/'checked.txt'
            if not ok.exists() or ok.read_text().strip()!=M.hashlib.sha256((P/'to-paint.png').read_bytes()+(P/'head-to-paint.png').read_bytes()).hexdigest():sys.exit(f'{name}: look at {P/"to-paint.png"} first, then run with --checked')
            todo=[k for k in L if '--redo' in sys.argv or not (P/k/'said.txt').exists() or (P/k/'said.txt').read_text(encoding='utf8')!=L[k]]
            def one(k):
                (P/k).mkdir(exist_ok=True)
                if '--heads' not in sys.argv:ask(P,L[k],P/k)
                if '--bodies' not in sys.argv:ask(P,L[k],P/k,True)      # --bodies: new clothes, the painted head stays
                (P/k/'said.txt').write_text(L[k],encoding='utf8')
            with ThreadPoolExecutor(2) as ex:list(ex.map(one,todo))
            for k in L:
                if '--heads' not in sys.argv:fit(P,k)
                fit_head(P,k)
        elif '--checked' in sys.argv:(P/'checked.txt').write_text(M.hashlib.sha256((P/'to-paint.png').read_bytes()+(P/'head-to-paint.png').read_bytes()).hexdigest());print(name,'marked as looked at')
        else:views(name);print(f'Look at {P/"to-paint.png"} and head-to-paint.png: fully dressed, nothing broken? Then: python studio/paint.py {name} --checked   and   --go')

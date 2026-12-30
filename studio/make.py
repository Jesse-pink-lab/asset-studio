"""The studio's one command.

  python studio/make.py woman-basket            one person
  python studio/make.py woman-basket girl       several
  python studio/make.py all                     every recipe
  python studio/make.py girl --redo             forget earlier steps
  python studio/make.py girl --cloth            only the movement and cloth, before painting
  python studio/make.py --list

A recipe is studio/people/recipes/<name>.json. Results land in output/<name>/out.
Steps that have not changed are kept, so a new colour takes under a minute.
"""
import json,sys,os,subprocess,time,hashlib,shutil,ctypes
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];HERE=Path(__file__).resolve().parent;OUT=ROOT/'output';REC=HERE/'people'/'recipes'
def find_blender():
    """the environment variable BLENDER, or the usual places"""
    if os.environ.get('BLENDER'):return os.environ['BLENDER']
    for p in [r'C:\Program Files\Blender Foundation\Blender 5.2\blender.exe','/Applications/Blender.app/Contents/MacOS/Blender',shutil.which('blender')]:
        if p and Path(p).exists():return str(p)
    sys.exit('Blender not found. Install Blender 5.2 from https://www.blender.org/download/ or set the variable BLENDER to its program file.')
BLENDER=find_blender()
ENV={**os.environ,'BLENDER_USER_RESOURCES':str(ROOT/'vendor'/'bl')}
GAME=sys.argv[sys.argv.index('--game')+1] if '--game' in sys.argv else 'village'          # which game's camera the pictures are drawn for
def free_gb():
    if os.name!='nt':
        try:return next(int(l.split()[1]) for l in open('/proc/meminfo') if l.startswith('MemAvailable'))/2**20
        except OSError:return 16.
    class M(ctypes.Structure):_fields_=[('l',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(k,ctypes.c_ulonglong) for k in 'abcdefg']
    m=M();m.l=ctypes.sizeof(M);ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m));return m.b/2**30
def blender(script,*args,log):
    r=subprocess.run([BLENDER,'-b','--factory-startup','--disable-autoexec','-P',str(HERE/'people'/script),'--',*map(str,args)],env=ENV,capture_output=True,text=True,encoding='utf8',errors='replace')
    text=r.stdout+r.stderr;log.write_text(text,encoding='utf8');bad=[l for l in text.splitlines() if 'Traceback' in l or 'SyntaxError' in l or l.startswith('FAIL')]
    if bad or r.returncode:raise RuntimeError(f'{script} {args[1:]}: '+' | '.join(text[text.find('Traceback'):].splitlines()[-4:] if 'Traceback' in text else bad[:3] or [f'Blender stopped with code {r.returncode}, see {log}']))
def key(*parts):return hashlib.sha256(json.dumps(parts,sort_keys=True).encode()).hexdigest()[:16]
def code(*names):return [hashlib.sha256((HERE/'people'/n).read_bytes()).hexdigest() for n in names]
def rights(rc):
    M=json.loads((HERE/'moves'/'moves.json').read_text());used=set()
    for k in('walk','carry_walk','idle'):used|=set(rc[k] if isinstance(rc.get(k),dict) else [rc[k]] if rc.get(k) else [])
    use=[{'part':'body, skin, hair, eyes','source':'MakeHuman / MPFB','licence':'CC0'},{'part':'cloth and metal surfaces','source':'Poly Haven, ambientCG','licence':'CC0'},{'part':'clothes, tools, hammer, sword and bow movement, code','source':'own work','licence':'own'}]
    if (OUT/rc['name']/'paint'/'base'/'said.txt').exists():use.append({'part':'painted surface: face, cloth, leather','source':'ChatGPT 6.3 Astra, painted over our own render','licence':'output belongs to the user; do not pass it off as made by hand'})
    for k in sorted(used):use.append({'part':f'walking or standing: {k}','source':('HOLD: Humanoid Omniskill Loco-manipulation Dataset, RAI Institute and Boston Dynamics, 2026, github.com/rai-opensource/hold' if 'HOLD' in M[k]['source'] else '100STYLE, Ian Mason, 2022, zenodo.org/records/8127870')+'; '+M[k]['source'],'licence':'CC BY 4.0: credit both here and in the game; changed: cut to one loop, moved to another body, mixed'})
    if 'strike' in rc['clips']:use.append({'part':'sword cut: stance, knees, lean and timing measured from a film; hand and blade path own work','source':'Schildwache Potsdam, Sword and Shield - 3 Basic Principles, youtube.com/watch?v=uRtk74bcYbE, 217 to 219 s','licence':'CC BY: credit it'})
    return {'may_be_in_a_sold_game':True,'may_be_sold_as_an_asset':True,'condition':'keep these credits with the asset','sources':use}
def recipe(name):
    """a settings file; with \"from\" it is the same person (body, clothes, painting) with other movements"""
    rc=json.loads((REC/f'{name}.json').read_text(encoding='utf8'));return {**recipe(rc['from']),**rc} if 'from' in rc else rc
def make(name,redo,pool,game):
    t0=time.time();rc=recipe(name);rc['name']=name
    if '--only' in sys.argv:rc['clips']=[c for c in rc['clips'] if c in sys.argv[sys.argv.index('--only')+1].split(',')]
    work=OUT/name
    (work/'out').mkdir(parents=True,exist_ok=True)
    for who in(rc.get('from'),name):                       # a painting that came with the studio, or one made here
        src=next((p for p in(OUT/str(who)/'paint',HERE/'people'/'paintings'/str(who)) if who and (p/'base').exists()),None)
        if src and src!=work/'paint' and not(who==name and (work/'paint'/'base').exists()):shutil.copytree(src,work/'paint',dirs_exist_ok=True)
    (work/'recipe.json').write_text(json.dumps(rc,indent=1),encoding='utf8')
    done_f=work/'steps.json';done={} if redo or not done_f.exists() else json.loads(done_f.read_text())
    def save(k,v):done[k]=v;done_f.write_text(json.dumps(done,indent=1))
    kb=key(rc['body'],code('body.py'))
    if done.get('body')!=kb:blender('body.py',work,log=work/'body.log');done.clear();save('body',kb);print(f'  {name}: body made ({time.time()-t0:.0f} s)',flush=True)
    colourless={k:v for k,v in rc.items() if k not in('colours','dye','clips','about','look','tools','name','basket_color','cell','draw','from')}
    def sheet_key(kc):
        return key(kc,rc.get('draw'),rc.get('colours'),json.loads(game.read_text()),code('sprites.py'),[hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((work/'paint').glob('*/*.png'))])
    def clip(c):
        k=key(colourless,rc.get('tools',{}).get(c),rc.get('basket_color') if c=='basket' else 0,kb,code('dress.py','motion.py','puppet.py',*(['hair.py'] if not {'veil','hood','helmet'}&set(rc['wear']) else [])),[hashlib.sha256((HERE/'moves'/f'{m}.npz').read_bytes()).hexdigest() for m in sorted({m for g in('walk','carry_walk','idle') for m in (rc.get(g) if isinstance(rc.get(g),dict) else [rc[g]] if rc.get(g) else [])})])
        if done.get(c)==k and (work/f'{c}.blend').exists():return False
        if '--same' in sys.argv and (work/f'{c}.blend').exists():
            if c in done and done.get('sheet '+c)==sheet_key(done[c]):save('sheet '+c,sheet_key(k))          # its pictures stay good too
            save(c,k);print(f'  {name}: {c} kept as it is',flush=True);return False
        with START:
            while free_gb()<5 and (RUNNING or DRAWING):time.sleep(3)
            t=time.time();time.sleep(4)          # let the last one take its memory before the next begins
        RUNNING.append(1)
        try:blender('dress.py',work,c,log=work/f'{c}.log')
        except Exception:(work/f'{c}.blend').unlink(missing_ok=True);done.pop(c,None);done_f.write_text(json.dumps(done,indent=1));raise          # an older result must never pass for the new one
        finally:RUNNING.pop()
        save(c,k);(work/f'{c}.blend1').unlink(missing_ok=True);print(f'  {name}: {c} dressed and moved ({time.time()-t:.0f} s)',flush=True);return True
    list(pool.map(clip,rc['clips']))
    if '--cloth' in sys.argv:print(f'{name}: cloth ready in {time.time()-t0:.0f} s',flush=True);return name,0
    from PIL import Image
    for c in rc['clips']:
        ks=sheet_key(done[c])
        if done.get('sheet '+c)==ks:continue
        n=json.loads((work/f'{c}.step.json').read_text())['frames'];B=16;L=drawn(work,c,rc);jobs=[L[a:a+B] for a in range(0,len(L),B)]+([] if '--noclose' in sys.argv else ['close'])
        for f in [*(work/'out').glob(f'*-{c}.batch*'),*(work/'out').glob(f'*-{c}.dark*'),*(work/'out').glob(f'*-{c}.mask*')]:f.unlink()
        for q in jobs:
            with GPU:
                with START:
                    while free_gb()<5 and (RUNNING or DRAWING):time.sleep(3)
                    DRAWING.append(1);time.sleep(3)
                try:
                    if q=='close':blender('sprites.py',work,game,c,','.join(map(str,moments(work,c,n))),'close',log=work/f'sprites-{c}-close.log')
                    else:blender('sprites.py',work,game,c,','.join(map(str,q)),log=work/f'sprites-{c}-{q[0]}.log')
                finally:DRAWING.pop()
        save('sheet '+c,ks)
    for look in ['']+['-'+k for k in rc.get('colours',{})]:pack(work,name+look,rc['clips'],json.loads(game.read_text())['px'])
    (work/'out'/'rights.json').write_text(json.dumps(rights(rc),indent=1),encoding='utf8')
    print(f'{name}: ready in {time.time()-t0:.0f} s -> {work/"out"}',flush=True);return name,time.time()-t0
MOMENTS={'hammer':(.20,.47,.60,.67,.75,.92),'strike':(0,.178,.25,.302,.377,.80),'shoot':(0,.145,.34,.61,.68,.84)}     # share of the loop: named moments, fixed on 29 December 2026
def drawn(work,c,rc):
    """which pictures of a movement are drawn: all, or with "draw": {"die": 16} the 16 that say most, close together where the body moves fast"""
    s=json.loads((work/f'{c}.step.json').read_text());n=s['frames'];want=rc.get('draw',{}).get(c) or json.loads((HERE/'games'/(GAME+'.json')).read_text()).get('draw',{}).get(c)
    if not want or want>=n:return list(range(n))
    if c in('walk','carry','basket','idle') or c=='take' and not rc.get('take',{}).get('hit'):return [k*n//want for k in range(want)]
    T=s['times'] or [i*s['seconds']/n for i in range(n)];hit=rc.get('take',{}).get('hit',0);W=[1/(.05+.12*abs(x-hit-.15)) if x>hit-.35 else 1.2 for x in T];C=[0]
    for i in range(1,n):C.append(C[-1]+W[i]*(T[i]-T[i-1]))
    out=sorted({min(range(n),key=lambda i:abs(C[i]-k*C[-1]/(want-1))) for k in range(want)});return out
def moments(work,c,n):
    """which six pictures the enlarged strip shows: fixed key moments of an action, evenly spaced for walking"""
    if c not in MOMENTS:return [round(k*n/6) for k in range(6)]
    s=json.loads((work/f'{c}.step.json').read_text());T=[x/s['seconds'] for x in (s['times'] or [i*s['seconds']/n for i in range(n)])];return [min(range(n),key=lambda i:abs(T[i]-m)) for m in MOMENTS[c]]
def pack(work,nm,clips,px):
    """crops every picture to the figure and lays them all into one sheet; the .json says where each one is and where the feet stand"""
    import numpy as np
    from PIL import Image,ImageFilter
    cut=[];dark=[];mask=[];anim={};out=work/'out';src=[p for c in clips for p in sorted(out.glob(f'{nm}-{c}.batch*.json'))]
    if not src or (out/f'{nm}.json').exists() and (out/f'{nm}.webp').exists() and max(p.stat().st_mtime for p in src)<(out/f'{nm}.json').stat().st_mtime:return
    for c in clips:
        st=json.loads((work/f'{c}.step.json').read_text());KS=drawn(work,c,json.loads((work/'recipe.json').read_text(encoding='utf8')));at_={k:i for i,k in enumerate(KS)};full=st['frames'];n=len(KS);R=[None]*(8*n);Q=[None]*(8*n)
        for b in sorted(out.glob(f'{nm}-{c}.batch*.json')):
            m=json.loads(b.read_text());im=np.asarray(Image.open(b.with_suffix('.png')).convert('RGBA'));C=m['cell']
            if 'dark' in m:dk=np.asarray(Image.open(out/f"{work.name}-{c}.dark{b.stem[-2:]}.png").convert('RGBA').getchannel('A').filter(ImageFilter.GaussianBlur(1.1)))
            mp_=out/f"{work.name}-{c}.mask{b.stem.split('batch')[1]}.png";mk=np.asarray(Image.open(mp_).convert('RGB')) if mp_.exists() else None
            for i in range(8*len(m['ks'])):
                d,k=divmod(i,len(m['ks']));y,x=i//m['cols']*C,i%m['cols']*C;f=im[y:y+C,x:x+C];a=f[...,3]>2;ys=np.where(a.any(1))[0];xs=np.where(a.any(0))[0];y0,y1,x0,x1=ys[0],ys[-1]+1,xs[0],xs[-1]+1
                if mk is not None:x0,y0,x1,y1=x0&~1,y0&~1,min(C,x1+1&~1),min(C,y1+1&~1)
                if y0==0 or x0==0 or y1==C or x1==C:print(f'  {nm} {c}: picture {i} touches its frame',flush=True)
                if 'dark' in m:
                    DW,DH,DC,DX,DU=m['dark'];sh=dk[i//DC*DH:(i//DC+1)*DH,i%DC*DW:(i%DC+1)*DW];b_=sh>6;yy=np.where(b_.any(1))[0];xx=np.where(b_.any(0))[0];Q[d*n+at_[m['ks'][k]]]=len(dark);dark.append((sh[yy[0]:yy[-1]+1,xx[0]:xx[-1]+1].copy(),int(xx[0]-DX),int(yy[0]-DU)))
                R[d*n+at_[m['ks'][k]]]=len(cut);cut.append((f[y0:y1,x0:x1].copy(),int(x0-C//2),int(y0-(C-m['foot']))));mask.append(mk[(y+y0)//2:(y+y1)//2,(x+x0)//2:(x+x1)//2].copy() if mk is not None else None)
        anim[c]={'frames':n,'dirs':list(range(8)),'seconds':st['seconds'],'stride':round(st['stride']*json.loads((HERE/'games'/(GAME+'.json')).read_text())['scale'],4),'times':st['times'] if n==full else [round((st['times'] or [i*st['seconds']/full for i in range(full)])[k],4) for k in KS],'pics':R,**({'shade':Q} if None not in Q else {})}
    def lay(cut,W):
        order=sorted(range(len(cut)),key=lambda i:-cut[i][0].shape[0]);x=y=h=0;pos={}
        for i in order:
            q=cut[i][0]
            if x+q.shape[1]+2>W:x=0;y+=h+2;h=0
            pos[i]=(x,y);x+=q.shape[1]+2;h=max(h,q.shape[0])
        H=(y+h+2+7)//8*8;S=np.zeros((H,W,*cut[0][0].shape[2:]),'u1')
        for i,(q,_,_) in enumerate(cut):x,y=pos[i];S[y:y+q.shape[0],x:x+q.shape[1]]=q
        return S,pos,H
    W=4096;S,pos,H=lay(cut,W);more={}
    if dark:
        D,pd,_=lay(dark,2048);Image.fromarray(D).save(out/f'{nm}-shadow.webp',quality=70,method=4);more={'shadow':{'image':f'{nm}-shadow.webp','scale':2,'about':'grey picture: how dark the ground is. shade: like pics, but one point here is two in the sheet'}}
        for a in anim.values():
            if 'shade' in a:a['shade']=[[*pd[i],dark[i][0].shape[1],dark[i][0].shape[0],dark[i][1],dark[i][2]] for i in a['shade']]
    if mask and all(q is not None for q in mask):
        K=np.zeros((H//2,W//2,3),'u1')
        for i,q in enumerate(mask):x,y=pos[i];K[y//2:y//2+q.shape[0],x//2:x//2+q.shape[1]]=q
        Image.fromarray(K).save(out/f'{nm}-mask.webp',quality=92,method=4);more['mask']=f'{nm}-mask.webp'
    Image.fromarray(S).save(out/f'{nm}.webp',quality=90,method=4)
    for a in anim.values():a['pics']=[[*pos[i],cut[i][0].shape[1],cut[i][0].shape[0],cut[i][1],cut[i][2]] for i in a['pics']]
    (out/f'{nm}.json').write_text(json.dumps({'image':f'{nm}.webp','px':px,'w':W,'h':H,'about':'pics: x, y, width, height in the sheet, then where its left top corner is seen from the feet; direction*frames+picture',**more,'anim':anim}));print(f'  {nm}: {len(cut)} pictures in {W}x{H}, {(out/(nm+".webp")).stat().st_size/1e6:.1f} MB',flush=True)
import threading;GPU=threading.Semaphore(2);START=threading.Lock();RUNNING=[];DRAWING=[]
if __name__=='__main__':
    if not (ROOT/'vendor'/'bl'/'extensions'/'user_default'/'mpfb').exists():sys.exit('Run this once first: python setup.py')
    a=[x for i,x in enumerate(sys.argv) if i and not x.startswith('--') and sys.argv[i-1] not in('--game','--only')];names=sorted(p.stem for p in REC.glob('*.json'))
    if '--list' in sys.argv or not a:
        for n in names:print(f'{n:22}',json.loads((REC/f"{n}.json").read_text(encoding="utf8")).get('about',''))
        sys.exit()
    want=names if a==['all'] else a;miss=[n for n in want if n not in names]
    if miss:sys.exit('No recipe: '+', '.join(miss))
    if shutil.disk_usage(ROOT).free<10*2**30:sys.exit('Less than 10 GB free on the disk.')
    import re                                              # a comment in the middle of a line swallows the code behind it (happened four times in December 2026)
    for f in sorted((HERE/'people').glob('*.py')):
        for i,l in enumerate(f.read_text(encoding='utf8').split('\n'),1):
            m=re.search(r"\s{2,}# ",l)
            if m and re.search(r";\s*[\w.\[\]']+\s*(=|\()",l[m.end():]):sys.exit(f'{f.name} line {i}: code behind a comment, it would never run: {l[m.start():m.start()+120].strip()}')
    game=HERE/'games'/(GAME+'.json');t=time.time();bad=[]
    with ThreadPoolExecutor(3) as pool,ThreadPoolExecutor(3) as people:
        for n,f in [(n,people.submit(make,n,'--redo' in sys.argv,pool,game)) for n in want]:
            try:f.result()
            except Exception as e:bad.append(n);print(f'{n}: FAILED, {e}',flush=True)
    print(f'{len(want)-len(bad)} of {len(want)} ready in {time.time()-t:.0f} s');sys.exit(bool(bad))

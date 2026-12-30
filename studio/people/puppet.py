# The puppet: turns recordings and staged actions into poses for our skeleton. Loaded by dress.py after the body exists.
# The figure looks to -Y, its left is +X. Lengths are metres of the figure itself; S is its size against 1.75 m.
# A pose is (q, h): q = world rotation per bone, h = where the hips are.
MOVES=json.loads((here.parent/'moves'/'moves.json').read_text());Q=Quaternion;V3=Vector;UPZ=V3((0,0,1))
RESTQ={b.name:b.matrix_local.to_quaternion() for b in rig.data.bones};HEAD0={b.name:b.head_local.copy() for b in rig.data.bones};TAIL0={b.name:b.tail_local.copy() for b in rig.data.bones};PAR={b.name:(b.parent.name if b.parent else None) for b in rig.data.bones}
S=Z;LEGL=(HEAD0['LeftLeg']-HEAD0['LeftUpLeg']).length+(HEAD0['LeftFoot']-HEAD0['LeftLeg']).length
def rot(x=0,y=0,z=0):
 """degrees: x bows forward, y leans to the figure's left, z turns to its left"""
 return Q((0,0,1),radians(z))@Q((0,1,0),radians(y))@Q((1,0,0),radians(x))
def ease(u,a,b):t=max(0,min(1,(u-a)/(b-a)));return t*t*(3-2*t)
def keys(u,K,wrap=True):
 """one smooth curve through (moment, value) pairs; values may be numbers or tuples. It rests only where the values rest or turn back, never in between"""
 K=sorted(K);tup=isinstance(K[0][1],(tuple,list));P=[(t,tuple(v) if tup else (v,)) for t,v in K]
 if wrap:P=[(t-1,v) for t,v in P[-2:]]+P+[(t+1,v) for t,v in P[:2]]
 P=[p for i,p in enumerate(P) if i==0 or p[0]-P[i-1][0]>1e-6]
 if u<=P[0][0]:r=P[0][1]
 elif u>=P[-1][0]:r=P[-1][1]
 else:
  i=next(i for i in range(len(P)-1) if P[i][0]<=u<=P[i+1][0]);r=[]
  def slope(i,c):
   if i==0 or i==len(P)-1:return 0.
   h0,h1=P[i][0]-P[i-1][0],P[i+1][0]-P[i][0];d0,d1=(P[i][1][c]-P[i-1][1][c])/h0,(P[i+1][1][c]-P[i][1][c])/h1
   if d0*d1<=0:return 0.
   w0,w1=2*h1+h0,h1+2*h0;return (w0+w1)/(w0/d0+w1/d1)
  h=P[i+1][0]-P[i][0];t=(u-P[i][0])/h
  for c in range(len(P[i][1])):r.append((2*t**3-3*t*t+1)*P[i][1][c]+(t**3-2*t*t+t)*h*slope(i,c)+(3*t*t-2*t**3)*P[i+1][1][c]+(t**3-t*t)*h*slope(i+1,c))
 return V3(r) if tup else r[0]
def world(q,b):
 """world rotation of a bone; bones without their own value follow the parent"""
 if b in q:return q[b]
 p=PAR[b];return world(q,p)@RESTQ[p].inverted()@RESTQ[b] if p else RESTQ[b]
def moved(q,b):return world(q,b)@RESTQ[b].inverted()
def where(q,h,b,pt=None):
 """where a point of bone b (given on the standing body) is now; without a point: the joint itself"""
 chain=[];x=b
 while x:chain.append(x);x=PAR[x]
 pos=h.copy();root=chain[-1]
 for c in reversed(chain[:-1]):pos=pos+moved(q,PAR[c])@(HEAD0[c]-HEAD0[PAR[c]])
 return pos if pt is None else pos+moved(q,b)@(pt-HEAD0[b])
def point(q,b,d,keep=None):
 """turns bone b so that it points along d, with as little twist as possible against its parent (or keep)"""
 r=RESTQ[b];base=keep if keep is not None else world(q,PAR[b])@RESTQ[PAR[b]].inverted()@r;cur=(base@r.inverted())@(TAIL0[b]-HEAD0[b]).normalized();q[b]=cur.rotation_difference(d.normalized())@base
def two(a,goal,l1,l2,pole):
 """elbow or knee between a and goal"""
 v=goal-a;d=min(v.length,(l1+l2)*.9985);v=v.normalized();c=max(-1,min(1,(l1*l1+d*d-l2*l2)/(2*l1*d)));p=(pole-v*pole.dot(v)).normalized();return a+v*(l1*c)+p*(l1*sqrt(1-c*c)),a+v*d
def leg(q,h,sd,ankle,foot=None,knee=None):
 """puts the ankle on a spot; the knee keeps its side"""
 f=q.get(sd+'Foot',world(q,sd+'Foot'));t=world(q,sd+'ToeBase');a=where(q,h,sd+'UpLeg');kn=where(q,h,sd+'Leg');pole=kn-(a+ankle)/2;fw=moved(q,'Hips')@V3((0,-1,0));pole=pole*3+fw*.25 if knee is None else knee
 l1=(HEAD0[sd+'Leg']-HEAD0[sd+'UpLeg']).length;l2=(HEAD0[sd+'Foot']-HEAD0[sd+'Leg']).length;k,e=two(a,ankle,l1,l2,pole)
 for b,x,y in((sd+'UpLeg',a,k),(sd+'Leg',k,e)):
  base=q.get(b,world(q,b));cur=(base@RESTQ[b].inverted())@(HEAD0[sd+('Leg' if b.endswith('UpLeg') else 'Foot')]-HEAD0[b]).normalized();q[b]=cur.rotation_difference((y-x).normalized())@base
 q[sd+'Foot']=foot if foot is not None else f;q[sd+'ToeBase']=t if foot is None else foot@RESTQ[sd+'Foot'].inverted()@RESTQ[sd+'ToeBase']
def reach(q,h,sd,grip,axis,out,elbow,w=1.,firm=True):
 """closes the hand round a spot: grip = where, axis = along the handle towards the thumb, out = where the knuckles look; elbow = where the elbow should go. w = how much of it.
 firm: the hand may turn round the handle until the wrist is as straight as it can be"""
 sg=1 if sd=='Left' else -1;names=(sd+'Shoulder',sd+'Arm',sd+'ForeArm',sd+'Hand');old={b:world(q,b) for b in names};n=dict(q);A=axis.normalized();k0=KN[sd].normalized();o0=(HD[sd]-k0*HD[sd].dot(k0)).normalized();hint=out.copy();R0=Matrix((o0,k0,o0.cross(k0))).transposed().inverted()
 free=axis.length<1e-6
 if free:A=V3((0,0,1))
 l1=(HEAD0[sd+'ForeArm']-HEAD0[sd+'Arm']).length;l2=(HEAD0[sd+'Hand']-HEAD0[sd+'ForeArm']).length;ch=moved(n,'Spine1')
 A0=A.copy()
 for turn_ in range(34 if free else 6 if firm else 1):
  O=(out-A*out.dot(A)).normalized();H=(Matrix((O,A,O.cross(A))).transposed()@R0).to_quaternion();wr=grip-H@(GC[sd]-HEAD0[sd+'Hand'])
  # the collarbone helps: up with a raised arm, forward with a far reach
  n[sd+'Shoulder']=ch@RESTQ[sd+'Shoulder'];s0=where(n,h,sd+'Arm');d=ch.inverted()@(wr-s0);reachL=d.length/(l1+l2);up_=max(0,atan2(d.z,max(.05,Vector((d.x,d.y)).length))+.6)*.30*min(1,reachL*1.2);fo=max(-.25,min(.45,(-d.y/max(.1,d.length))*.32*min(1.2,reachL)))
  if OUT=='shoot':up_*=.12;fo=min(fo,.12) if sd=='Left' else min(fo,-.10)      # an archer's shoulders stay down; the back pulls, not the neck
  n[sd+'Shoulder']=ch@Q((0,1,0),-up_*sg)@Q((0,0,1),-fo*sg)@RESTQ[sd+'Shoulder'];s1=where(n,h,sd+'Arm');e,wr2=two(s1,wr,l1,l2,elbow);f=(wr2-e).normalized()
  if free:A=(hint-f*hint.dot(f)).normalized();out=(out.normalized().lerp(f,.28 if turn_<24 else .15) if out.normalized().dot(f)>-.8 else f).normalized();continue
  sq=A0-f*A0.dot(f)
  if sq.length>.05:sq.normalize();t_=degrees(acos(max(-1,min(1,A0.dot(sq)))));A=A0.slerp(sq,min(1,38/max(t_,1e-3)*1.)) if firm and t_>1e-3 else A0
  want=f-A*f.dot(A)
  if firm and want.length>.15:
   now=O;to=want.normalized();c=now.dot(to);out=now.lerp(to,.75 if turn_ else .5) if c>-.9 else now
 point(n,sd+'Arm',e-s1);point(n,sd+'ForeArm',wr2-e);n[sd+'Hand']=H@RESTQ[sd+'Hand']
 tw=lambda v:(v-f*v.dot(f)).normalized();fk=moved(n,sd+'ForeArm')@k0;a_,b_=tw(fk),tw(H@k0);an=atan2(a_.cross(b_).dot(f),a_.dot(b_));n[sd+'ForeArm']=Q(f,an*.55)@n[sd+'ForeArm'];n[sd+'Arm']=Q((e-s1).normalized(),an*.12)@n[sd+'Arm']
 AXES.setdefault(sd,[]).append(None if free else A0.copy())
 bend=degrees(acos(max(-1,min(1,(H@HD[sd].normalized()).dot(f)))));BENDS.setdefault(sd,[]).append((bend,(wr2-wr).length))
 for b in names:q[b]=old[b].slerp(n[b],w) if w<1 else n[b]
BENDS={};AXES={}
def trunk(q,pel,che,head,neck=.5):
 """hips, back, neck and head from three turns"""
 for b in('Hips','LHipJoint','RHipJoint'):q[b]=pel@RESTQ[b]
 for b,w in(('LowerBack',.30),('Spine',.65),('Spine1',1)):q[b]=pel.slerp(che,w)@RESTQ[b]
 for b,w in(('Neck',neck*.7),('Neck1',neck*1.3),('Head',1)):q[b]=che.slerp(head,min(1,w))@RESTQ[b]
 for sd in('Left','Right'):q[sd+'Shoulder']=che@RESTQ[sd+'Shoulder']
def recorded(mix,n):
 """a loop from one recording or a mixture, n pictures. mix: {"old_fw":.6,"s3_slow_walk":.4}. Returns poses, step length, seconds"""
 mix={mix:1.} if isinstance(mix,str) else mix;tot=sum(mix.values());D={k:np.load(here.parent/'moves'/(k+'.npz')) for k in mix};out=[];step=sum(MOVES[k]['stride_leg']*w for k,w in mix.items())/tot*LEGL;sec=sum(MOVES[k]['seconds']*w for k,w in mix.items())/tot
 al={}
 for k in mix:
  al[k]={}
  for b,d in MOVES[k]['segments'].items():
   ch=b.replace('ForeArm','Hand') if 'ForeArm' in b else b.replace('Arm','ForeArm') if 'Arm' in b else b.replace('UpLeg','Leg') if 'UpLeg' in b else b.replace('Leg','Foot') if 'Leg' in b else None
   if ch:al[k][b]=(HEAD0[ch]-HEAD0[b]).normalized().rotation_difference(V3(d))
  for sd in('Left','Right'):                                # the recordings stand with arms out and palms down: fingers along the arm, thumb forward
   f=V3(MOVES[k]['segments'][sd+'ForeArm']).normalized();t=V3((0,-1,0));t=(t-f*t.dot(f)).normalized();k0=KN[sd].normalized();o0=(HD[sd]-k0*HD[sd].dot(k0)).normalized()
   al[k][sd+'Hand']=(Matrix((f,t,f.cross(t))).transposed()@Matrix((o0,k0,o0.cross(k0))).transposed().inverted()).to_quaternion()
 for i in range(n):
  q={};h=V3((0,0,0));W=0
  for k,w in mix.items():
   d=D[k];m=len(d['q']);t=i/n*m;a=int(t);f=t-a;names=[str(x) for x in d['names']];W+=w
   for j,b in enumerate(names):
    if b not in RESTQ:continue
    x=Q(d['q'][a%m][j]).slerp(Q(d['q'][(a+1)%m][j]),f)@al[k].get(b,Q())@RESTQ[b];q[b]=x if b not in q else q[b].slerp(x,w/W)
   p=V3(d['hips'][a%m]).lerp(V3(d['hips'][(a+1)%m]),f);h=h+p*w
  h=h/tot*LEGL;h.z+=HEAD0['Hips'].z-HEAD0['LeftUpLeg'].z*1.0 if False else 0;out.append((q,V3((h.x,h.y,h.z))))
 # the recording's hip height is measured from its own floor; put the lowest ankle on ours
 low=min(where(q,h,s+'Foot').z for q,h in out for s in('Left','Right'));dz=HEAD0['LeftFoot'].z-low
 return [(q,h+V3((0,0,dz))) for q,h in out],step,sec
def soles(sd):
 """heel, ball and toe tip of a foot on the standing body"""
 a,t,e=HEAD0[sd+'Foot'],HEAD0[sd+'ToeBase'],TAIL0[sd+'ToeBase'];return [(sd+'Foot',V3((a.x,a.y+.045*S,0))),(sd+'Foot',V3((t.x,t.y,0))),(sd+'ToeBase',V3((e.x,e.y,0)))]
def plant(L,step,soft=3):
 """a standing foot rolls: the part that carries it keeps its spot, first the heel, then the ball, then the toes"""
 n=len(L);fw=V3((0,-1,0))*step/n;fix={}
 for sd in('Left','Right'):
  P=[[where(q,h,b,p) for b,p in soles(sd)] for q,h in L];low=[min(p.z for p in ps) for ps in P];fl=min(low);W=[]
  for ps,lo in zip(P,low):w=[max(0.,.010*S-(p.z-lo)) for p in ps];t=sum(w);W.append([x/t for x in w])
  go=lambda k:sum((((P[(k+1)%n][i]-P[k][i])+fw)*W[k][i] for i in range(3)),V3())       # how the carrying part moves over the ground until the next picture
  G=[go(k) for k in range(n)];down=[step<.02 or (low[k]-fl<.022*S and G[k].xy.length*n<1.25*max(step,.3)) for k in range(n)]
  if all(down):C_=[V3()]*n if step>=.02 else [sum((p for p in (ps[1] for ps in P)),V3())/n-P[k][1] for k in range(n)]
  else:
   s0=next(k for k in range(n) if down[k] and not down[k-1]);C_=[None]*n;k=0
   while k<n:
    if not down[(s0+k)%n]:k+=1;continue
    run=[]
    while k<n and down[(s0+k)%n]:run.append((s0+k)%n);k+=1
    c=[V3()]
    for a in run[:-1]:c.append(c[-1]-G[a])
    m=sum(c,V3())/len(c)
    for a,x in zip(run,c):C_[a]=x-m
   for k in range(n):                                       # in the air the correction passes over from the last stand to the next
    if C_[k] is not None and down[k]:continue
    b_=next(d for d in range(1,n+1) if down[(k-d)%n]);a_=next(d for d in range(1,n+1) if down[(k+d)%n]);t=ease(b_/(a_+b_),0,1);C_[k]=C_[(k-b_)%n].lerp(C_[(k+a_)%n],t)
  fix[sd]=([where(q,h,sd+'Foot') for q,h in L],C_)
 for k,(q,h) in enumerate(L):
  for sd in('Left','Right'):
   A,C_=fix[sd];g=A[k]+V3((C_[k].x,C_[k].y,0));g.z+=max(0,HEAD0[sd+'Foot'].z-.004-g.z);leg(q,h,sd,g)
 return L
def settle(L):
 """in every picture the lowest sole touches the ground exactly"""
 P=soles('Left')+soles('Right')
 m=[min(where(q,h,b,p).z for b,p in P) for q,h in L];n=len(m)
 for _ in range(1):m=[.25*m[i-1]+.5*m[i]+.25*m[(i+1)%n] for i in range(n)]
 return [(q,h-V3((0,0,z))) for (q,h),z in zip(L,m)]
# ---------- what the hands do while walking ----------
def swing_clear(q,h,extra=0):
 """arms hang clear of skirt, cape and belt"""
 T=WEAR['tunic'];o=RC.get('arms_out',5+(70 if T.get('hem',.5)<.3 else 25)*T.get('flare',.05)+(4 if 'cape' in WEAR else 0))+extra
 for sd,sg in(('Left',1),('Right',-1)):
  c=moved(q,'Spine1');el=c.inverted()@(where(q,h,sd+'Hand')-where(q,h,sd+'Arm'));now=degrees(atan2(el.x*sg,-el.z));need=max(0,min(16,o+3-now));K=Q((c@V3((0,1,0))).normalized(),radians(-need*sg))
  for b in('Arm','ForeArm','Hand'):q[sd+b]=K@world(q,sd+b)
def look(q,late=0.):
 """everybody looks somewhere: down the road, at a neighbour, at the ground before them. gaze = (degrees up, degrees to the left)"""
 p_,y_=RC.get('gaze_'+OUT,RC.get('gaze',(0,0)))
 for b,w in(('Neck',.25),('Neck1',.3),('Head',.45)):
  K=Q((0,0,1),radians(y_*w));K=K@Q(((moved(q,'Spine1')@V3((1,0,0))).normalized()),radians(-p_*w))
  for c in('Neck','Neck1','Head')[('Neck','Neck1','Head').index(b):]:q[c]=K@world(q,c)
def loose_arms(q,h,part):
 """recorded walkers often keep their elbows bent as if jogging: a relaxed arm hangs longer. Keeps only this part of the bend, the rhythm stays"""
 for sd in('Left','Right'):
  a,b,c=(where(q,h,sd+k) for k in('Arm','ForeArm','Hand'));u,f=(b-a).normalized(),(c-b).normalized();ax=f.cross(u)
  if ax.length>.02:
   K=Q(ax.normalized(),u.angle(f)*(1-part));fo,ha=K@world(q,sd+'ForeArm'),K@world(q,sd+'Hand');q[sd+'ForeArm']=fo;q[sd+'Hand']=ha
def calm(L,bones,w):
 """takes part of the swing out of some bones"""
 n=len(L)
 for b in bones:
  m=world(L[0][0],b).copy()
  for i,(q,h) in enumerate(L[1:],2):x=world(q,b);m=m.slerp(x,1/i)
  for q,h in L:q[b]=world(q,b).slerp(m,w)
def wider(L,bones,f):
 """makes the swing of some bones larger by this factor, round their own middle"""
 n=len(L)
 for b in bones:
  m=world(L[0][0],b).copy()
  for i,(q,h) in enumerate(L[1:],2):m=m.slerp(world(q,b),1/i)
  for q,h in L:
   d=world(q,b)@m.inverted()
   if d.w<0:d.negate()
   a,an=d.to_axis_angle();q[b]=Q(a,an*f)@m
def turn_hand(q,sd,target,w=1.):
 """rolls hand and forearm so that the handle would point to target"""
 h_=moved(q,sd+'Hand');f=(h_@HD[sd]).normalized();fl=lambda v:v-f*v.dot(f);a,b=fl(h_@KN[sd]),fl(V3(target))
 if a.length<.05 or b.length<.15:return
 a.normalize();b.normalize();an=atan2(a.cross(b).dot(f),a.dot(b))*w;q[sd+'Hand']=Q(f,an)@world(q,sd+'Hand');q[sd+'ForeArm']=Q((moved(q,sd+'ForeArm')@(HEAD0[sd+'Hand']-HEAD0[sd+'ForeArm'])).normalized(),an*.55)@world(q,sd+'ForeArm')
def lean(q,pitch=0,side=0,head=0,turn=0):
 """bends the back on top of a recording; the head gives back what it is told"""
 y=moved(q,'Hips')@V3((0,-1,0));a=atan2(y.x,-y.y);F=Q((0,0,1),a);ax=lambda p,s,t:F@rot(p,s,t)@F.inverted()
 for b,w in(('LowerBack',.35),('Spine',.7),('Spine1',1)):q[b]=ax(pitch*w,side*w,turn*w)@world(q,b)
 K=ax(pitch,side,turn)
 for sd in('Left','Right'):
  for b in('Shoulder','Arm','ForeArm','Hand'):q[sd+b]=K@q[sd+b]
 for b,w in(('Neck',.7),('Neck1',.4),('Head',.15)):q[b]=ax(pitch*w-head*(1-w),side*w,turn*w)@world(q,b)
# ---------- the clips ----------
LOAD={}                                                    # where a carried thing is in each picture: matrix
WALK=RC.get('walk',{'s3_normal_walk':1});CARRYWALK=RC.get('carry_walk',WALK);IDLE=RC.get('idle','neutral_id')
def over(L,s):
 """hips go over the foot that stands"""
 n=len(L);d=[max(-1,min(1,(where(q,h,'RightFoot').z-where(q,h,'LeftFoot').z)/(.05*S))) for q,h in L]
 for _ in range(4):d=[.25*d[i-1]+.5*d[i]+.25*d[(i+1)%n] for i in range(n)]
 return [(q,h+V3((s*S*x,0,0))) for (q,h),x in zip(L,d)]
def make_walk(n):
 L,step,sec=recorded(WALK,n);swing=RC.get('swing',1.)
 if swing<1:calm(L,['LeftArm','LeftForeArm','RightArm','RightForeArm'],1-swing)
 if swing>1:wider(L,['LeftArm','LeftForeArm','LeftHand','RightArm','RightForeArm','RightHand'],swing)
 n_=len(L);foot_=[max(-1,min(1,(where(q,h,'RightFoot').z-where(q,h,'LeftFoot').z)/(.05*S))) for q,h in L]        # +1: stands on the left foot
 for _ in range(5):foot_=[.25*foot_[i-1]+.5*foot_[i]+.25*foot_[(i+1)%n_] for i in range(n_)]
 if 'sword' in TOOLS or 'axe' in TOOLS:calm(L,['RightArm','RightForeArm','RightHand'],.55)
 if 'bow' in TOOLS:calm(L,['LeftArm','LeftForeArm','LeftHand'],.7)
 if 'shield' in TOOLS:calm(L,['LeftArm','LeftForeArm','LeftHand'],.6)
 for k,(q,h) in enumerate(L):
  # rock: the trunk settles over the foot that carries, a little late
  st_=RC.get('stoop',(0,0,7));late_=foot_[(k-max(1,n_//14))%n_];lean(q,st_[0]+.35*RC.get('rock',0)*abs(late_),st_[1]+RC.get('rock',0)*late_*RC.get('rock_sign',1),st_[2]);loose_arms(q,h,RC.get('elbow',.6));look(q);swing_clear(q,h)
  for sd in('Left','Right'):
   if sd=='Right' and('sword' in TOOLS or 'axe' in TOOLS):turn_hand(q,sd,(-.34,-1,-.35));q['RightHand']=rot(74,0,0)@world(q,'RightHand')
   elif sd=='Left' and 'bow' in TOOLS:turn_hand(q,sd,(-.30,-.83,.47))
   elif sd=='Left' and 'torch' in TOOLS:pass
   elif sd=='Left' and 'shield' in TOOLS:
    K_=Q((0,1,0),radians(-9))
    for b_ in('Arm','ForeArm','Hand'):q['Left'+b_]=K_@world(q,'Left'+b_)
    turn_hand(q,sd,(0,-1,.12),1.);LOAD.setdefault('shield',{})[k]=V3((.97,-.10,.10)).normalized()
   else:turn_hand(q,sd,(0,-1,-.2),.35)
  if 'torch' in TOOLS:g=where(q,h,'LeftArm')+V3((.10*S,-.30*S,.02*S));reach(q,h,'Left',g,V3((.1,-.15,1)),V3((0,-1,.2)),V3((.5,.1,-1)))
 L=settle(plant(over(settle(L),RC.get('sway',.006)),step))
 if 'stick' in TOOLS:                                       # a stick that stands on the ground with the other foot
  # set down with the left heel, stands on its spot while the body passes, then swings forward; the hand never slides
  LOAD['stick']={};ys=[where(q,h,'LeftFoot').y for q,h in L];p0=ys.index(min(ys));sh=[where(q,h,'RightArm') for q,h in L];m=sum(sh,V3())/n;hold=m.z-.20*S;ST=.62;way=step*ST
  for i,(q,h) in enumerate(L):
   w=((i-p0)%n)/n;c=m.y-.22*S
   if w<ST:y=c-way/2+step*w;up=0;pr_=sin(pi*w/ST)**1.5;lean(q,3.2*pr_,2.8*pr_,2*pr_)      # the back settles onto the staff while it stands
   else:v=(w-ST)/(1-ST);y=c+way/2-way*keys(v,[(0,0),(.12,-.03),(.5,.52),(.88,1.02),(1,1)],wrap=False);up=.085*S*sin(pi*v)**1.3
   tip=V3((m.x-.13*S,y,up));tx=sh[i].x-.045*S;ty=m.y-.31*S+(y-c)*.34;dz=(hold*hold-(tx-tip.x)**2-(ty-y)**2)**.5;top=V3((tx,ty,up+dz));ax=(top-tip).normalized()
   reach(q,h,'Right',top,ax,V3((.05,-1,-.1)),V3((-.75,.45,-.7)));LOAD['stick'][i]=(tip,ax)
 return L,step,sec
def ear(sg):
 """middle and direction of the woven loop at the rim, turned a little towards the body"""
 f_=radians(RC.get('ear',20));return V3((.224*cos(f_)*sg,.168*sin(f_),.132)),V3((-.202*sin(f_)*sg,.150*cos(f_),0)).normalized()
def hold_ears(q,h,M):
 R_=M.to_3x3().normalized()
 for sd,sg in(('Left',1),('Right',-1)):
  c_,t_=ear(sg);o_=RC.get('ear_out',(-.4,-.8,.2));e_=RC.get('ear_elbow',(.3,1,0));reach(q,h,sd,M@(c_+t_*.004),R_@(t_*-1),V3((o_[0]*sg,o_[1],o_[2])),V3((e_[0]*sg,e_[1],e_[2])))
def make_basket(n):
 """a filled basket against the belly: elbows in, back a little behind the hips, short steps"""
 k_=RC.get('basket_size',1.);L,step,sec=recorded(CARRYWALK,n);L=settle(plant(over(settle(L),RC.get('sway',.006)),step));zs=[h.z for _,h in L];zm=sum(zs)/n;out=[]
 if RC.get('basket_way')=='hand':calm(L,['LeftArm','LeftForeArm'],RC.get('hand_calm',.55))
 for i,(q,h) in enumerate(L):
  if RC.get('basket_way')!='head':look(q)
  way=RC.get('basket_way','belly');fc_=moved(q,'Spine1')@V3((0,-1,0));tw_=degrees(atan2(fc_.x,-fc_.y))*RC.get('basket_twist',.8);sw_=.012*S*sin(2*pi*i/n+RC.get('basket_late',.6))+.004*S*sin(4*pi*i/n);late=L[(i-max(1,n//12))%n][1];bob=(late.z-zm)*1.5+.004*S*sin(4*pi*i/n+RC.get('basket_late',.6)*2);front=WEAR['tunic'].get('loose',.02);st_=RC.get('stoop',(0,0,0));roll=(where(q,h,'LeftUpLeg').z-where(q,h,'RightUpLeg').z)*18
  if way=='lug':
   lean(q,RC.get('lug_lean',-6),0,8);ch=moved(q,'Spine1');X=ch@V3((1,0,0));X.z=0;X.normalize();Y=V3((-X.y,X.x,0));sh=(where(q,h,'LeftArm')+where(q,h,'RightArm'))/2;w_=2*pi*i/n
   top=sh-Y*(.235*S+.030*k_)+V3((0,0,-RC.get('lug_low',.47)*S+.010*S*sin(2*w_-1.1)))+X*(.018*S*sin(w_+.5));LOAD[i]=Matrix.Translation(top)@Matrix((X,Y,V3((0,0,1)))).transposed().to_4x4()@rot(5*sin(2*w_-.6),4*sin(w_+.4),0).to_matrix().to_4x4()@Matrix.Translation((0,0,-.232*k_))@Matrix.Scale(k_,4)
   for sd,sg in(('Left',1),('Right',-1)):reach(q,h,sd,top+X*(.047*S*sg),X*-sg,V3((0,-.5,-.85)),X*(.6*sg)+Y*.7+V3((0,0,-.3)))
   out.append((q,h));continue
  if way=='hand':
   lean(q,1,RC.get('hand_tilt',-6),RC.get('hand_head',-2));loose_arms(q,h,.45);swing_clear(q,h,RC.get('hand_clear',5));K_=Q((moved(q,'Spine1')@V3((0,1,0))).normalized(),radians(-RC.get('hand_out',5)))@Q((moved(q,'Spine1')@V3((1,0,0))).normalized(),radians(-RC.get('hand_fore',4)))
   for b_ in('Arm','ForeArm','Hand'):q['Left'+b_]=K_@world(q,'Left'+b_)
   turn_hand(q,'Left',(0,-1,0),1.);turn_hand(q,'Right',(0,-1,-.2),.35);w_=2*pi*i/n;LOAD[i]=Matrix.Translation(where(q,h,'LeftHand',GC['Left']))@rot(7*sin(w_+RC.get('basket_late',.6)),4*sin(2*w_),90).to_matrix().to_4x4()@Matrix.Translation((0,0,-.232*k_))@Matrix.Scale(k_,4)
   out.append((q,h));continue
  if way=='head':
   lean(q,-3,0,13);tp_=max(v.co.z for v in skin.data.vertices);b=where(q,h,'Head',V3((HEAD0['Head'].x,HEAD0['Head'].y-.012*S,tp_+.018*S+.07*k_)));hq_=moved(q,'Head');LOAD[i]=Matrix.Translation(b)@(rot(2.4*sin(4*pi*i/n-.9),2.2*sin(2*pi*i/n-.7),0)@Q().slerp(hq_,.35)).to_matrix().to_4x4()@Matrix.Scale(k_,4)
   swing_clear(q,h);turn_hand(q,'Left',(0,-1,-.2),.35);reach(q,h,'Right',LOAD[i]@V3((-.203,-.045,.043)),V3((0,1,.08)),V3((.28,0,1)),V3((-1,-.10,-.25)),firm=False)
   out.append((q,h));continue
  if way=='hip':                                            # on the left hip, one arm round it, the body leans away
   lean(q,-2,-5,-4,12);Y_=rot(0,0,20);b=V3((h.x*.8+.050*S,h.y-((.110+RC.get('basket_fore',0))*S+front+.145*k_),HEAD0['Hips'].z+(.090+RC.get('basket_up',0))*S+bob));b.x+=sw_;LOAD[i]=Matrix.Translation(b)@(rot(0,0,tw_)@Y_@rot(4,6-roll*.6,0)).to_matrix().to_4x4()@Matrix.Scale(k_,4)
   hold_ears(q,h,LOAD[i])
  else:
   low_=way=='low';lean(q,(-9 if low_ else -6)+st_[0]*.5,0,(-4 if low_ else -8)+st_[2]*(1.5 if low_ else .6))
   b=V3((h.x*.8,h.y-((.135+RC.get('basket_fore',0))*S+front+(.165 if low_ else .150)*k_),HEAD0['Hips'].z+((.035 if low_ else .115)+RC.get('basket_up',0)+.02*(1-k_))*S+bob*(1.5 if low_ else 1)));b.x+=sw_;LOAD[i]=Matrix.Translation(b)@rot(3+1.5*sin(4*pi*i/n),-roll*.7,tw_).to_matrix().to_4x4()@Matrix.Scale(k_,4)
   hold_ears(q,h,LOAD[i])
  out.append((q,h))
 return out,step,sec*RC.get('carry_pace',1.)
def make_carry(n):
 """a sack across the right shoulder: the back leans away and forward, the sack settles just after each step"""
 L,step,sec=recorded(CARRYWALK,n);L=settle(L);z0_=sum(h.z for _,h in L)/n;L=[(q,V3((h.x,h.y,z0_+(h.z-z0_)*1.7-.020*S))) for q,h in L]       # under a load the knees stay softer and give more at every step
 L=settle(plant(over(L,RC.get('sway',.006)),step));zs=[h.z for _,h in L];zm=sum(zs)/n;out=[]
 for i,(q,h) in enumerate(L):
  late=(L[(i-max(1,n//6))%n][1].z-zm);press=max(-1,min(1,-late/.022));lean(q,17+3.5*press,11+1.5*press,15);ch=moved(q,'Spine1');s0=where(q,h,'RightArm')
  LOAD.setdefault('give2',{})[i]=max(-1,min(1,-(L[(i-max(1,n//4))%n][1].z-zm)/.022));LOAD.setdefault('give',{})[i]=press;LOAD[i]=Matrix.Translation(s0+ch@V3((-.012*S,.035*S,.112*S))+V3((0,0,(late-(h.z-zm))*1.9-.006)))@(ch.slerp(Q(),.35)@rot(-5+late*150,9,6)).to_matrix().to_4x4()
  gv=LOAD['give'][i];M3=LOAD[i].to_3x3();root=V3((0,-.283,-(.075+.070*gv)*.952));tip=V3((0,-1,-.55)).normalized();ou,el=ch@V3(RC.get('sack_out',(-.25,-.55,.80))),ch@V3(RC.get('sack_elbow',(-.60,-.45,-.80)))
  for turn_ in range(3):                                     # the closed fist bends the soft neck until it lies straight across the palm
   t_=dict(q);reach(t_,h,'Right',LOAD[i]@(root+tip*.062),M3@-tip,ou,el);f=(where(t_,h,'RightHand')-where(t_,h,'RightForeArm')).normalized();w=M3@tip
   for D_ in(AXES,BENDS):D_['Right'].pop()
   sq=w-f*w.dot(f);tip=(M3.inverted()@w.normalized().lerp(sq.normalized(),.7)).normalized() if sq.length>.05 else tip
  LOAD.setdefault('neck',{})[i]=(root,tip);reach(q,h,'Right',LOAD[i]@(root+tip*.062),M3@-tip,ou,el)
  K_=Q((moved(q,'Spine1')@V3((0,1,0))).normalized(),radians(-15))
  for b_ in('Arm','ForeArm','Hand'):q['Left'+b_]=K_@world(q,'Left'+b_)
  turn_hand(q,'Left',(0,-1,-.2),.35);out.append((q,h))
 return out,step,sec
def stand(sd,x,y,yaw,heel=0,lift=0):
 """ankle spot and foot turn for a standing foot; heel raises it over the toe"""
 R=rot(heel,0,yaw);toe=HEAD0[sd+'ToeBase']-HEAD0[sd+'Foot'];flat=rot(0,0,yaw);a=V3((x*S,y*S,HEAD0[sd+'Foot'].z+lift*S));return a+flat@toe-R@toe,R@RESTQ[sd+'Foot']
def staged(n,f):
 """an action from its own full-body description: f(u) gives hips, chest, head, feet, hands"""
 out=[];WANT=[]
 for i in range(n):
  u=i/n;P=f(u);q={};br=.004*S*sin(2*pi*u);h=V3((P['hip'][0]*S,P['hip'][1]*S,HEAD0['Hips'].z+P['hip'][2]*S));trunk(q,rot(*P['pelvis']),rot(*P['chest']),rot(*P['head']))
  for sd in('Left','Right'):
   for b in('UpLeg','Leg'):q[sd+b]=rot(0,0,P['feet'][sd][2]*.85+(10 if sd=='Left' else -10))@RESTQ[sd+b]
   a,fr=stand(sd,*P['feet'][sd]);leg(q,h,sd,a,fr,rot(0,0,P['feet'][sd][2]+(8 if sd=='Left' else -8))@V3((0,-1,0)))
   if len(P['feet'][sd])>3 and P['feet'][sd][3]>0:q[sd+'ToeBase']=rot(0,0,P['feet'][sd][2])@RESTQ[sd+'ToeBase']          # the heel is up, the toes stay flat
  if P.get('ShieldW'):                                    # from the shoulder, but held to the world: it faces the foe however the chest turns
   v,a_,n_=P['ShieldW'];P['Left']=(tuple((where(q,h,'LeftArm')+V3(v)*S)/S),a_,n_,(.55,.35,-.8));LOAD.setdefault('shield',{})[i]=V3(n_).normalized()
  if P.get('LeftC'):                                      # a free arm, told from the shoulder and the chest
   v,o,e=P['LeftC'];cR=moved(q,'Spine1');reach(q,h,'Left',where(q,h,'LeftArm')+cR@(V3(v)*S),V3((0,0,0)),cR@V3(o),cR@V3(e))
  if P.get('quiver') and P['quiver'][0]>0:
   w_,up=P['quiver'];QR=rot(0,-34,0)@rot(8,0,0) if False else (Q((0,1,0),radians(-34))@Q((1,0,0),radians(8)));qv=where(q,h,'Spine1',V3((-.045*W,.185*W,HEAD0['RightArm'].z-.075*W))+QR@V3((0,0,.315+up)));g,ax,o,e=P['Right'];P['Right']=(tuple(V3(g).lerp(qv/S,w_)),ax,o,e)
  out.append((q,h));WANT.append(P)
 for sd in('Left','Right'):
  if not WANT[0].get(sd):continue
  go=lambda i,qq,th:(lambda g,ax,o,e:reach(qq,out[i][1],sd,V3(g)*S,V3(ax),V3(o),Q((V3(g)*S-where(qq,out[i][1],sd+'Arm')).normalized(),radians(th))@V3(e),firm=OUT!='shoot' or sd=='Left'))(*WANT[i][sd])
  TH=elbows(n,sd,out,go,lambda i:WANT[i][sd][1])
  for i in range(n):go(i,out[i][0],TH[i])
 return out
def turned(q,h,sd):
 """how far the hand is turned about the forearm, from thumb up with a bent elbow; a real arm reaches about 85 degrees to either side"""
 a,b,c=(where(q,h,sd+k) for k in('Arm','ForeArm','Hand'));u,f=(b-a).normalized(),(c-b).normalized();n0=-(u-f*u.dot(f));M_=moved(q,sd+'Hand');d_=(M_@HD[sd]).normalized();k=M_@KN[sd];k=d_.rotation_difference(f)@(k-d_*k.dot(d_))        # the bend of the wrist taken off first
 if n0.length<.17:return 0.
 n0.normalize();k.normalize();return degrees(atan2(n0.cross(k).dot(f),n0.dot(k)))
def elbows(n,sd,L,go,ax_):
 """swings the elbow round the line from shoulder to hand until the hand can really be held that way, in one smooth course over the whole loop"""
 G=list(range(-165,166,15));m=len(G);C=[];every=max(1,n//52);K=list(range(0,n,every))
 for i in K:
  row=[]
  for th in G:
   q=dict(L[i][0]);go(i,q,th);h=L[i][1]
   for D_ in(AXES,BENDS):D_[sd].pop()
   e=where(q,h,sd+'ForeArm');a,b=where(q,h,'Hips'),where(q,h,'Neck');u=b-a;t_=max(0,min(1,(e-a).dot(u)/u.dot(u)));d=(e-a-u*t_).length;up=max(0,e.z-where(q,h,sd+'Arm').z-.03)
   A_=V3(ax_(i));f_=(where(q,h,sd+'Hand')-e).normalized();lim_,own_=(84,4) if OUT=='shoot' else (50,.5)      # an archer draws with a high elbow, at the very end of what the forearm can turn
   row.append((max(0,abs(turned(q,h,sd))-lim_)/10)**2+((max(0,abs(A_.normalized().dot(f_))-.80)/.05)**2 if A_.length>.1 else 0)+(max(0,.20*S-d)/.02)**2+(up/.10)**2*.6*(OUT!='shoot')+(th/90)**2*own_)
  C.append(row)
 best=None;N_=len(K)
 for s0 in range(m):                                         # cheapest course that ends where it began
  if C[0][s0]>min(C[0])+30:continue
  v=[1e9]*m;v[s0]=C[0][s0];back=[]
  for i in list(range(1,N_))+[0]:
   nv=[];bk=[]
   for j in range(m):
    c,k=min((v[k]+((j-k)**2)*1.2,k) for k in range(max(0,j-3),min(m,j+4)));nv.append(c+(C[i][j] if i else (0 if j==s0 else 1e9)));bk.append(k)
   v=nv;back.append(bk)
  if best is None or v[s0]<best[0]:
   j=s0;path=[]
   for bk in reversed(back):path.append(j);j=bk[j]
   best=(v[s0],[s0]+path[::-1][:-1])
 T=[float(G[j]) for j in best[1]]
 for _ in range(4):T=[.25*T[i-1]+.5*T[i]+.25*T[(i+1)%N_] for i in range(N_)]
 return [T[(i//every)%N_]*(1-(i%every)/every)+T[(i//every+1)%N_]*(i%every)/every for i in range(n)]
def make_hammer(n):
 """drives a stake with a big hammer in both hands: over the head, down on the stake, and the head springs straight back up the way it came.
 A full circle past the hip, as a smith does it, was tried in rounds 12 and 13: from the game's view it looks as if the hammer fell to the ground beside the stake. Poses are our own"""
 T=V3((-.03,-.92,.70));D0=V3((-.13,-.985,-.06)).normalized();G0=T+V3((0,0,.084))-D0*.47;LG=RC.get('hands_apart',.24)
 def swing(u):
  an=radians(keys(u,[(0,66),(.08,82),(.18,104),(.28,128),(.38,152),(.44,160),(.48,146),(.51,112),(.538,58),(.565,0),(.595,0),(.63,17),(.72,30),(.82,42),(.92,54)]))
  side=keys(u,[(0,-.20),(.10,-.40),(.22,-.32),(.38,-.07),(.50,0),(.565,0),(.70,0),(.90,-.10)])
  g=G0+V3(keys(u,[(0,(-.09,.02,.36)),(.08,(-.13,.02,.49)),(.18,(-.14,.03,.68)),(.28,(-.10,.06,.86)),(.38,(-.05,.17,1.00)),(.44,(-.04,.20,1.02)),(.48,(-.03,.08,.97)),(.51,(-.02,-.08,.76)),(.538,(-.01,-.09,.40)),(.565,(0,0,0)),(.595,(0,0,0)),(.63,(0,.01,.035)),(.72,(-.01,.01,.085)),(.82,(-.03,.01,.16)),(.92,(-.06,.015,.26))]))
  return g,(D0*cos(an)+V3((0,0,1))*sin(an)+V3((side,0,0))).normalized(),D0*sin(an)-V3((0,0,1))*cos(an)
 def along(a,b,m):                                             # a stretch of the way, measured by the hammer's head
  U=[a+(b-a)*i/m for i in range(m+1)];P=[(lambda q:q[0]+q[1]*.47)(swing(x%1)) for x in U];W=[0]
  for x,y in zip(P,P[1:]):W.append(W[-1]+(y-x).length)
  def at(s):
   s*=W[-1];k=next((i for i in range(m) if W[i+1]>=s),m-1);return U[k]+(U[k+1]-U[k])*(s-W[k])/max(1e-9,W[k+1]-W[k])
  return at
 W0,W1,W2,U2=.485,.665,.715,.63;fall,rise=along(.44,.565,240),along(U2,1.44,300)
 def f(w_):
  if W0<=w_<W1:x=(w_-W0)/(W1-W0);u=fall(.20*x+.80*x*x)          # falls faster and faster, quickest at the blow
  elif W1<=w_<W2:u=keys(w_,[(W1,.565),(.690,.600),(W2,U2)],wrap=False)
  else:x=((w_-W2)%1)/(1+W0-W2);r_,e_=.14,.18;v_=1/(1-r_/2-e_/2);u=rise(v_*x*x/(2*r_) if x<r_ else v_*(x-r_/2) if x<1-e_ else 1-v_*(1-x)**2/(2*e_))%1      # one unbroken lift
  dp=LOAD.setdefault('dip',{})[round(w_*n)]=-.014*ease(u,.565,.58)*(1-ease(u,.62,.74));g,ax,kn=swing(u);g=g+V3((0,0,dp*(1-ease(u,.592,.63)) if .5<u<.63 else 0));LOAD.setdefault('face',{})[round(w_*n)]=kn.copy()
  return dict(hip=keys(u,[(0,(-.01,.09,-.115)),(.18,(-.02,.02,-.065)),(.38,(-.01,-.045,-.035)),(.46,(0,-.055,-.040)),(.54,(.01,.045,-.120)),(.565,(.01,.115,-.165)),(.60,(.01,.135,-.205)),(.70,(.01,.125,-.170)),(.88,(0,.11,-.140))]),
   pelvis=keys(u,[(0,(16,0,-14)),(.20,(4,0,-20)),(.42,(-7,0,-10)),(.50,(8,0,0)),(.57,(25,0,6)),(.68,(24,0,2)),(.90,(20,0,-10))]),
   chest=keys(u,[(0,(18,-4,-30)),(.10,(11,-5,-34)),(.22,(4,-4,-29)),(.42,(-13,0,-12)),(.49,(6,0,-2)),(.565,(42,2,7)),(.60,(52,2,6)),(.70,(38,0,-4)),(.90,(25,-3,-22))]),
   head=keys(u,[(0,(22,0,0)),(.20,(12,0,3)),(.42,(4,0,2)),(.57,(34,0,2)),(.70,(31,0,0)),(.90,(26,0,0))]),
   feet={'Left':(.19,-.22+.10*ease(u,.10,.24)*(1-ease(u,.455,.55)),18,0,.045*sin(pi*max(0,min(1,(u-.10)/.14)))+.050*sin(pi*max(0,min(1,(u-.455)/.095)))),'Right':(-.21,.17,-32,keys(u,[(0,4),(.40,0),(.55,16),(.70,14),(.90,6)]))},
   Right=(g,ax,kn,V3((-.85,.30,-.30))),Left=(g-ax*LG,ax,kn,V3((.85,.20,-.35))))
 LOAD['stake']=(T,);return staged(n,f),0,1.75
def make_kill(n):
 """a blow meant to kill. Not from life: strong poses held long, the blow itself in three pictures, one picture beyond the end, the blade stuck and torn free
 (after Mariel Cartwright, Powerful and Effective Animation, GDC China 2014: holds, few pictures between, overshoot). Body mechanics and hands stay possible"""
 E=1.93;k=lambda w,K:keys(w,[(x/E,v) for x,v in K],wrap=False)
 eg,ea,et,ma=(V3(RC.get(k_,d_)) for k_,d_ in(('kill_g',(.02,-1.14,.60)),('kill_ax',(-.45,-.80,-.42)),('kill_tn',(0,-1,.2)),('kill_mid',(-.45,-.90,.26))))
 at=lambda v,x=0,y=0,z=0:tuple(v+V3((x,y,z)))
 def f(w):
  sh=lambda a:a*sin(w*E*2*pi*13)*(1 if .44<w*E<.66 else 0)                 # muscles tremble under the raised sword
  g=V3(k(w,[(0,(-.21,-.44,.98)),(.10,(-.24,-.50,.93)),(.34,(-.26,.20,1.76)),(.46,(-.17,.31,1.82)),(.665,(-.15,.35,1.81)),(.700,(-.24,-.22,1.72)),(.733,(-.12,-1.10,1.22)),(.767,at(eg,0,-.02,-.05)),(.83,at(eg,0,.05,.03)),(1.10,tuple(eg)),(1.17,at(eg,0,-.02,-.02)),(1.27,(-.02,-.62,1.02)),(1.42,(-.20,-.36,1.10)),(1.70,(-.22,-.42,1.00)),(E,(-.21,-.44,.98))]))+V3((sh(.006),0,sh(.008)))
  ax=V3(k(w,[(0,(.20,-.82,.54)),(.10,(.22,-.86,.42)),(.34,(-.05,.55,.83)),(.46,(.12,.93,.22)),(.665,(.16,.97,.05)),(.700,(-.18,.10,.98)),(.733,tuple(ma)),(.767,at(ea,0,.04,-.06)),(.83,tuple(ea)),(1.10,tuple(ea)),(1.17,at(ea,0,0,.03)),(1.27,(.16,-.92,.30)),(1.42,(.10,-.74,.66)),(1.70,(.19,-.82,.54)),(E,(.20,-.82,.54))]))
  tn=V3(k(w,[(0,(0,-1,-.6)),(.34,(-.3,-.6,.6)),(.665,(-.2,-.4,.9)),(.700,(0,-1,.2)),(.733,(.05,-.4,-1)),(.767,tuple(et)),(1.17,tuple(et)),(1.42,(0,-1,-.4)),(E,(0,-1,-.6))]))
  up=k(w,[(0,0),(.12,0),(.36,.15),(.50,.20),(.665,.21),(.705,.10),(.728,0),(1.20,0),(1.32,.07),(1.46,0),(E,0)]);ry=k(w,[(0,-.25),(.12,-.25),(.36,-.16),(.665,-.13),(.728,-.80),(1.20,-.80),(1.46,-.27),(1.60,-.25),(E,-.25)]);toe=k(w,[(0,2),(.12,6),(.36,22),(.665,26),(.70,-14),(.735,0),(1.20,0),(1.32,16),(1.44,-6),(1.52,0),(E,2)])
  return dict(hip=k(w,[(0,(-.02,.03,-.100)),(.10,(-.02,-.01,-.150)),(.36,(-.01,.17,-.055)),(.50,(-.01,.205,-.045)),(.665,(-.01,.225,-.050)),(.700,(-.01,.02,-.060)),(.735,(-.02,-.40,-.215)),(.767,(-.02,-.47,-.300)),(.83,(-.02,-.445,-.262)),(1.10,(-.02,-.440,-.278)),(1.17,(-.02,-.455,-.292)),(1.30,(-.02,-.20,-.180)),(1.50,(-.02,.02,-.110)),(E,(-.02,.03,-.100))]),
   pelvis=k(w,[(0,(4,0,-20)),(.10,(12,0,-10)),(.36,(-9,0,-44)),(.665,(-13,0,-50)),(.700,(-2,0,-24)),(.735,(16,0,12)),(.767,(27,0,24)),(.83,(23,0,20)),(1.17,(25,0,21)),(1.32,(8,0,-10)),(1.55,(4,0,-20)),(E,(4,0,-20))]),
   chest=k(w,[(0,(8,0,-16)),(.10,(24,0,-2)),(.36,(-16,-6,-66)),(.50,(-23,-8,-76)),(.665,(-27,-9,-80)),(.700,(2,-4,-40)),(.735,(44,2,18)),(.767,(68,6,40)),(.83,(58,5,33)),(1.10,(61,5,34)),(1.17,(66,5,36)),(1.32,(14,0,-14)),(1.55,(6,0,-17)),(E,(8,0,-16))]),
   head=k(w,[(0,(3,0,-3)),(.10,(-6,0,0)),(.36,(16,0,8)),(.665,(22,0,12)),(.735,(-14,0,2)),(.767,(-30,0,-4)),(1.17,(-28,0,-4)),(1.32,(2,0,0)),(E,(3,0,-3))]),
   feet={'Right':(-.17,ry,-8,toe,up),'Left':(.19,.27,50,k(w,[(0,4),(.36,0),(.665,0),(.735,44),(1.17,48),(1.40,14),(E,4)]))},
   Right=(tuple(g),ax,tn,V3((-.80,.35,-.60))),ShieldW=(k(w,[(0,(.03,-.36,-.10)),(.10,(.04,-.30,-.12)),(.36,(-.02,-.46,-.02)),(.665,(-.03,-.49,.02)),(.700,(.08,-.40,-.10)),(.735,(.30,-.10,-.22)),(.767,(.37,.06,-.18)),(1.17,(.35,.04,-.20)),(1.36,(.16,-.26,-.16)),(1.60,(.03,-.36,-.10)),(E,(.03,-.36,-.10))]),(0,-.10,1),k(w,[(0,(.15,-1,.05)),(.36,(-.05,-1,.05)),(.665,(-.08,-1,.06)),(.735,(.85,-.5,.1)),(.767,(.98,-.05,.15)),(1.17,(.98,-.08,.12)),(1.36,(.6,-.8,.05)),(1.60,(.15,-1,.05)),(E,(.15,-1,.05))])))
 return staged(n,f),0,E
def make_die(n):
 """struck down: throws up an arm, the blow folds him over and drives him back, the knees give, he drops on them, sways, falls on his face and lies still.
 Plays once. The last half second only brings the cloth back to the beginning and is never shown"""
 E=4.2;k=lambda w,K:keys(w,[(x/E,v) for x,v in K],wrap=False);O=V3((0,0,0))
 def f(w):
  hy=[(0,0),(.20,.05),(.30,.09),(.37,.27),(.52,.47),(.72,.54),(.95,.52),(1.20,.46),(1.42,.24),(1.55,.06),(3.55,.06),(4.1,0),(E,0)]
  hip=k(w,[(x,(-.01 if x<1 or x>4 else .03,y,z)) for (x,y),z in zip(hy,(-.03,-.05,-.06,-.12,-.17,-.30,-.475,-.485,-.62,-.815,-.815,-.03,-.03))])
  back=k(w,[(0,0),(.34,0),(.48,.52),(1,.52),(3.55,.52),(4.05,0),(E,0)]);lift=k(w,[(0,0),(.35,0),(.43,.09),(.52,0),(E,0)]);kn=k(w,[(0,0),(.62,0),(.95,1),(1.3,1),(3.5,1),(4.05,0),(E,0)]);fl=k(w,[(0,0),(1.22,0),(1.55,1),(3.5,1),(4.05,0),(E,0)])
  lh=k(w,[(0,(.24,-.20,.98)),(.18,(.10,-.42,1.58)),(.30,(.08,-.44,1.64)),(.37,(.34,-.16,1.30)),(.55,(.05,-.10,1.10)),(.95,(.02,.06,.80)),(1.22,(.10,-.10,.74)),(1.50,(.42,-.72,.10)),(1.62,(.40,-.74,.05)),(3.5,(.40,-.74,.05)),(4.05,(.24,-.20,.98)),(E,(.24,-.20,.98))])
  rh=k(w,[(0,(-.25,-.16,.96)),(.18,(-.30,-.34,1.22)),(.30,(-.30,-.36,1.28)),(.37,(-.50,-.02,1.32)),(.55,(-.12,.02,1.12)),(.95,(-.08,.08,.82)),(1.22,(-.24,.10,.60)),(1.50,(-.36,-.36,.10)),(1.62,(-.38,-.34,.05)),(3.5,(-.38,-.34,.05)),(4.05,(-.25,-.16,.96)),(E,(-.25,-.16,.96))])
  return dict(hip=hip,pelvis=k(w,[(0,(2,0,0)),(.30,(-5,0,-8)),(.37,(10,0,10)),(.55,(16,0,14)),(.95,(8,0,8)),(1.22,(14,0,6)),(1.42,(52,0,6)),(1.55,(86,0,8)),(3.5,(86,0,8)),(4.05,(2,0,0)),(E,(2,0,0))]),
   chest=k(w,[(0,(4,0,0)),(.18,(-6,0,-10)),(.30,(-11,3,-14)),(.37,(34,12,24)),(.46,(46,14,28)),(.72,(36,8,18)),(.95,(22,5,10)),(1.10,(30,3,8)),(1.22,(24,2,6)),(1.42,(66,0,8)),(1.55,(93,0,10)),(1.63,(88,0,10)),(1.72,(91,0,10)),(3.5,(91,0,10)),(4.05,(4,0,0)),(E,(4,0,0))]),
   head=k(w,[(0,(0,0,0)),(.20,(-12,0,6)),(.30,(-8,0,10)),(.37,(26,-14,-26)),(.50,(34,-8,-14)),(.95,(26,0,0)),(1.22,(36,0,4)),(1.42,(-10,0,14)),(1.55,(-6,0,40)),(1.72,(-2,0,44)),(3.5,(-2,0,44)),(4.05,(0,0,0)),(E,(0,0,0))]),
   feet={'Left':(.12,-.06+back*.8+.22*kn+.20*fl,14,8*back+62*kn+18*fl,.04*lift),'Right':(-.13,.08+back+.12*kn+.20*fl,-16,10*back+60*kn+18*fl,lift)},
   Left=(tuple(lh),O,V3((.4,-.5,.8)),V3((.8,.4,-.5))),Right=(tuple(rh),O,V3((-.4,-.5,.8)),V3((-.8,.4,-.5))))
 return staged(n,f),0,E
TAKES=here.parents[1]/'assets'/'takes'
def make_take(n):
 """a movement made by the motion model (Kimodo) on our body, played once. RC['take']: {"name":"die_spin_1","mirror":false,"from":s,"to":s}
 Turns come from the model, the bones are ours; nothing of the body goes below the ground, and what stands or lies on it touches it"""
 T_=RC['take'];d=np.load(next(f_ for f_ in(TAKES/(T_['name']+'.npz'),TAKES.with_name('moves2')/(T_['name']+'.npz')) if f_.exists()) if not T_['name'].startswith('2:') else TAKES.with_name('moves2')/(T_['name'][2:]+'.npz'));G,P=d['R'].astype('f8'),d['P'].astype('f8');nm={str(v):i for i,v in enumerate(d['names'])};fps=float(d['fps']);C_=np.array([[1,0,0],[0,0,-1],[0,1,0.]]);G=C_@G@C_.T;P=P@C_.T
 if T_.get('mirror'):M_=np.diag([-1.,1,1]);G=M_@G@M_;P=P@M_;sw=lambda s_:s_.replace('Left','#').replace('Right','Left').replace('#','Right');nm={sw(k_):v_ for k_,v_ in nm.items()}
 a_=int(T_.get('from',0)*fps);b_=min(len(P),int(T_['to']*fps)+1) if 'to' in T_ else len(P);G,P=G[a_:b_],P[a_:b_];m=len(P);sec=(m-1)/fps;WP=T_.get('warp')                 # warp: [[time shown, time in the recording], ...]: holds, faster blows
 if WP:sec=WP[-1][0]
 MP={'Hips':'Hips','LHipJoint':'Hips','RHipJoint':'Hips','LowerBack':'Spine1','Spine':'Spine2','Spine1':'Chest','Neck':'Neck1','Neck1':'Neck2','Head':'Head'}
 for sd in('Left','Right'):MP.update({sd+'Shoulder':sd+'Shoulder',sd+'Arm':sd+'Arm',sd+'ForeArm':sd+'ForeArm',sd+'Hand':sd+'Hand',sd+'UpLeg':sd+'Leg',sd+'Leg':sd+'Shin',sd+'Foot':sd+'Foot',sd+'ToeBase':sd+'ToeBase'})
 al={}
 for sd in('Left','Right'):                                 # how each limb lay in the model's own standing pose, against ours
  for b,ch in((sd+'Arm',sd+'ForeArm'),(sd+'ForeArm',sd+'Hand'),(sd+'UpLeg',sd+'Leg'),(sd+'Leg',sd+'Foot')):
   v=P[:,nm[MP[ch]]]-P[:,nm[MP[b]]];r=np.einsum('kji,kj->ki',G[:,nm[MP[b]]],v).mean(0);al[b]=(HEAD0[ch]-HEAD0[b]).normalized().rotation_difference(V3(r).normalized())
  f=al[sd+'ForeArm']@(HEAD0[sd+'Hand']-HEAD0[sd+'ForeArm']).normalized();t=V3((0,-1,0));t=(t-f*t.dot(f)).normalized();k0=KN[sd].normalized();o0=(HD[sd]-k0*HD[sd].dot(k0)).normalized();al[sd+'Hand']=(Matrix((f,t,f.cross(t))).transposed()@Matrix((o0,k0,o0.cross(k0))).transposed().inverted()).to_quaternion()
 leg=np.linalg.norm(P[0,nm['LeftShin']]-P[0,nm['LeftLeg']])+np.linalg.norm(P[0,nm['LeftFoot']]-P[0,nm['LeftShin']]);our=(HEAD0['LeftLeg']-HEAD0['LeftUpLeg']).length+(HEAD0['LeftFoot']-HEAD0['LeftLeg']).length;k_=our/leg;H=P[:,nm['Hips']]*k_;H[:,:2]-=H[0,:2]
 FAT=[('Hips',.115),('Spine1',.125),('Head',.105),('LeftLeg',.058),('RightLeg',.058),('LeftForeArm',.045),('RightForeArm',.045),('LeftHand',.035),('RightHand',.035),('LeftArm',.075),('RightArm',.075)];out=[]
 for i in range(n):
  x=min(m-1.001,i/max(1,n-1)*(m-1)) if not WP else max(0,min(m-1.001,(float(np.interp(i/max(1,n-1)*sec,[w_[0] for w_ in WP],[w_[1] for w_ in WP]))-T_.get('from',0))*fps));a=int(x);f=x-a;q={}
  for b in RESTQ:
   if b in MP:g=nm[MP[b]];q[b]=Matrix(G[a,g].tolist()).to_quaternion().slerp(Matrix(G[min(m-1,a+1),g].tolist()).to_quaternion(),f)@al.get(b,Q())@RESTQ[b]
  h=V3(H[a]).lerp(V3(H[min(m-1,a+1)]),f);out.append((q,h))
 if T_.get('lead') and('sword' in TOOLS or 'axe' in TOOLS):                    # the model knows nothing of a sword: the blade may lag behind while he winds up, at the blow it lies in line with the forearm and arrives first
  ht=T_['hit'];LM=[(0,95),(ht-.12,95),(ht-.01,38),(ht+.22,45),(ht+.50,85),(sec,95)];lm=lambda x:float(np.interp(x,[a_ for a_,_ in LM],[b_ for _,b_ in LM]))
  for i,(q,h) in enumerate(out):
   f_=(where(q,h,'RightHand')-where(q,h,'RightForeArm')).normalized();ax_=(moved(q,'RightHand')@KN['Right']).normalized();an=ax_.angle(f_);l_=radians(lm(i/max(1,n-1)*sec))
   if an>l_ and ax_.cross(f_).length>1e-4:q['RightHand']=Q(ax_.cross(f_).normalized(),an-l_)@world(q,'RightHand')
 low=[]
 for q,h in out:low.append(min([where(q,h,b,p).z for sd in('Left','Right') for b,p in soles(sd)]+[where(q,h,b).z-r*S for b,r in FAT]))
 L_=[-x for x in low];W_=5                                  # lift (or lower) smoothly, but never less than what the ground demands
 for _ in range(3):L_=[max(-low[i],sum(L_[max(0,min(n-1,i+j))] for j in range(-W_,W_+1))/(2*W_+1)) for i in range(n)]
 return [(q,h+V3((0,0,z))) for (q,h),z in zip(out,L_)],0,sec
def make_strike(n):
 if RC.get('strike_way')=='kill':return make_kill(n)
 """a flat cut from right to left on a lunge. Stance, knees, lean and order (foot lands, then the blade comes through, then a held finish) from a recorded fighter:
 Schildwache Potsdam, Sword and Shield - 3 Basic Principles, 217 to 219 s, CC BY: front knee about 100 degrees, back leg 172, feet 0.75 m apart, trunk 25 to 30 degrees forward"""
 BASH=1.10 if 'shield' in TOOLS else 0;SEC_=1.77+BASH;K_=[(x/SEC_,u) for x,u in((0,0),(.13,.10),(.51,.31),(.65,.355),(.785,.44),(.925,.535),(1.065,.605),(1.24,.655),(1.58,.84),(1.77,1),*([(SEC_,2)] if BASH else []))]                # the guard is a short gathering, not a rest
 def f(w_):
  u=keys(w_,[k_ for k_ in K_ if k_[1]<=1],wrap=False) if w_*SEC_<1.77 else 0.;P=cut(u)
  if w_*SEC_>=1.77:                                         # then a blow with the shield: gathers behind it, steps in, the left shoulder drives it forward, back to the guard
   x=(w_*SEC_-1.77)/BASH;ga=ease(x,0,.26)*(1-ease(x,.26,.44));bl=ease(x,.27,.46)*(1-ease(x,.58,.98));st_=ease(x,.20,.42)*(1-ease(x,.62,.94));up=.055*sin(pi*max(0,min(1,(x-.20)/.22)))+.045*sin(pi*max(0,min(1,(x-.62)/.32)))
   add=lambda a,b,w:tuple(p+q*w for p,q in zip(a,b));P['hip']=add(add(P['hip'],(0,.045,-.025),ga),(.01,-.215,-.045),bl);P['pelvis']=add(add(P['pelvis'],(0,0,8),ga),(7,0,-14),bl);P['chest']=add(add(P['chest'],(2,0,15),ga),(12,-3,-27),bl);P['head']=add(P['head'],(-4,0,14),bl)
   R_=P['feet']['Right'];P['feet']['Right']=(R_[0],R_[1]-.25*st_,R_[2],R_[3]*(1-st_)-9*sin(pi*max(0,min(1,(x-.28)/.16))),up);L_=P['feet']['Left'];P['feet']['Left']=(L_[0],L_[1],L_[2],L_[3]+20*bl)
   v,a_,n_=P['ShieldW'];P['ShieldW']=(add(add(v,(.05,.10,.02),ga),(-.05,-.135,.11),bl),a_,V3(n_).lerp(V3((-.05,-1,.10)),max(ga*.5,bl)))
   g_,ax_,tn_,el_=P['Right'];sw=ease(x,0,.28)*(1-ease(x,.66,.97));P['Right']=(tuple(V3(g_).lerp(V3((-.37,-.27,1.10)),sw)),V3(ax_).normalized().slerp(V3((-.30,-.28,.91)).normalized(),sw),V3(tn_).lerp(V3((-.2,-1,-.2)),sw),el_)      # the sword waits upright at the right shoulder, clear of the shield
  return P
 def cut(u):
  g=V3(keys(u,[(0,(-.21,-.44,.98)),(.10,(-.25,-.38,1.05)),(.22,(-.43,-.08,1.33)),(.30,(-.52,.10,1.50)),(.36,(-.54,-.06,1.47)),(.42,(-.46,-.70,1.36)),(.475,(-.23,-1.055,1.24)),(.53,(.10,-1.065,1.12)),(.59,(.36,-.92,1.05)),(.64,(.36,-.76,1.05)),(.73,(.08,-.58,1.07)),(.84,(-.19,-.44,1.03))]))
  ax=V3(keys(u,[(0,(.20,-.82,.54)),(.10,(.16,-.78,.60)),(.22,(-.30,.10,.95)),(.30,(-.42,.42,.80)),(.36,(-.84,.36,.40)),(.42,(-.94,-.24,.26)),(.475,(-.74,-.66,.12)),(.53,(-.34,-.94,.06)),(.59,(.08,-.99,.10)),(.64,(.20,-.93,.30)),(.73,(.28,-.80,.53)),(.84,(.25,-.80,.54))]))
  tn=V3(keys(u,RC.get('edge',[(0,(0,-1,-.6)),(.31,(-.5,-.4,.8)),(.42,(.2,-1,.1)),(.50,(1,-.3,.1)),(.60,(.9,.3,.2)),(.74,(.2,-.6,-.5)),(.88,(0,-1,-.6))])))
  step=ease(u,.27,.41)*(1-ease(u,.66,.80));up=(sin(pi*max(0,min(1,(u-.27)/.14)))*.060 if u<.5 else sin(pi*max(0,min(1,(u-.66)/.14)))*.135)
  toe=keys(u,[(0,2),(.27,4),(.33,-4),(.39,-14),(.43,0),(.63,0),(.68,24),(.73,4),(.765,-8),(.80,0)])
  return dict(hip=keys(u,[(0,(-.02,.03,-.100)),(.10,(-.02,.025,-.080)),(.27,(.01,.075,-.085)),(.34,(0,.01,-.095)),(.42,(-.02,-.19,-.110)),(.51,(-.02,-.325,-.165)),(.58,(-.02,-.335,-.168)),(.66,(-.01,-.17,-.120)),(.74,(.01,-.01,-.100)),(.82,(.01,.025,-.095)),(.92,(-.015,.030,-.096))]),
   pelvis=keys(u,[(0,(4,0,-20)),(.29,(0,0,-30)),(.40,(6,0,-14)),(.50,(13,0,8)),(.62,(13,0,12)),(.85,(4,0,-18))]),chest=keys(u,[(0,(8,0,-16)),(.10,(7,0,-18)),(.31,(-4,-8,-70)),(.38,(3,-5,-60)),(.45,(20,0,-10)),(.51,(25,3,22)),(.58,(25,4,32)),(.70,(12,2,12)),(.88,(8,0,-14))]),
   head=keys(u,[(0,(3,0,-3)),(.31,(0,0,-6)),(.50,(6,0,2)),(.88,(3,0,-3))]),
   feet={'Right':(-.17,-.25-.36*step,-8,toe,up),'Left':(.19,.27,50,keys(u,[(0,4),(.27,0),(.42,26),(.52,34),(.66,32),(.82,6)]))},
   Right=(g,ax,tn,V3((-.80,.35,-.60))),**(dict(ShieldW=(keys(u,[(0,(.03,-.36,-.10)),(.20,(.0,-.38,-.05)),(.33,(-.02,-.40,-.02)),(.44,(.07,-.36,-.08)),(.53,(.12,-.31,-.12)),(.64,(.11,-.31,-.12)),(.84,(.03,-.36,-.10))]),(0,-.10,1),keys(u,[(0,(.15,-1,.05)),(.33,(.05,-1,.08)),(.53,(.42,-.92,.05)),(.64,(.40,-.92,.05)),(.84,(.15,-1,.05))]))) if 'shield' in TOOLS else {}),LeftC=None if 'shield' in TOOLS else(keys(u,[(0,(.05,-.40,-.16)),(.31,(.10,-.47,-.06)),(.44,(.20,-.30,-.18)),(.53,(.17,-.27,-.12)),(.64,(.16,-.28,-.13)),(.84,(.05,-.40,-.16))]),(-.45,-.35,.8),(.6,.55,-.55)))
 return staged(n,f),0,SEC_
def make_shoot(n):
 """side-on: over the shoulder to the quiver, arrow to the string, draw with the back, a held breath, loose: hand flies back past the ear, bow rolls forward"""
 SEC_=3.5;K_=[(x/SEC_,u) for x,u in((0,0),(.10,.03),(.50,.145),(.58,.165),(1.16,.285),(1.40,.35),(1.95,.47),(2.31,.62),(2.42,.655),(2.84,.70),(3.36,.92),(3.5,1))];warp=lambda w:keys(w,K_,wrap=False)   # each part gets the time it needs: the way from quiver to string and the moment after the shot could not be followed before
 REL=next(i for i in range(n) if warp(i/n)>=.62);REL+=REL%2
 def f(w_):
  u=warp(w_);ix=round(w_*n)
  bow=V3(keys(u,[(0,(.12,-.36,.84)),(.05,(.12,-.36,.84)),(.18,(.07,-.44,1.10)),(.27,(-.01,-.50,1.25)),(.36,(-.105,-.53,1.37)),(.42,(-.145,-.62,1.378)),(.48,(-.150,-.685,1.364)),(.62,(-.150,-.690,1.360)),(.645,(-.150,-.703,1.342)),(.70,(-.125,-.72,1.35)),(.80,(-.01,-.62,1.20)),(.97,(.12,-.36,.84))]));tip=keys(u,[(0,-60),(.05,-60),(.18,-28),(.27,-11),(.36,-2),(.44,0),(.62,0),(.645,-12),(.69,-34),(.78,-46),(.97,-60)])
  sn,cs=sin(radians(-tip)),cos(radians(tip));A=V3((0,-sn,cs));back=V3((0,cs,sn));draw=ease(u,.35,.47);gone=u>=.62;pull=.155+RC.get('draw_length',.47)*draw;st=bow+back*pull+A*.055+V3((-.018,0,0))
  quiver=V3((-.085,.315,1.585));out_=V3((-.30,-.02,1.52));low_=V3((-.20,-.02,.92));past=V3((-.33,.19,1.44))
  if u<.62:h_=V3(keys(u,[(0,tuple(low_)),(.03,tuple(low_)),(.052,(-.43,-.06,1.16)),(.076,(-.48,.03,1.44)),(.100,(-.40,.17,1.74)),(.120,(-.26,.28,1.74)),(.145,tuple(quiver)),(.16,tuple(quiver)),(.205,(-.25,.34,1.80)),(.24,(-.30,-.12,1.76)),(.275,(-.06,-.36,1.24)),(.62,(-.06,-.36,1.24))],wrap=False));h_=h_.lerp(st,ease(u,.235,.285))
  else:h_=st.lerp(past,ease(u,.615,.655)).lerp(V3((-.34,.10,1.30)),ease(u,.695,.80)).lerp(low_,ease(u,.775,.95))
  if .15<u<.285:                                          # the arrow travels in the hand
   t=ease(u,.195,.268);way=(V3((.52,-.35,-.78)).lerp(-back,t)+V3((-.55*sin(pi*t),-.25*sin(pi*t),.10*sin(pi*t)))).normalized();LOAD.setdefault('arrow',{})[ix]=((h_-way*.02)*S,way)
  if ix==REL:LOAD.setdefault('arrow',{})[ix]=(V3((-.168,-.835,1.415))*S,V3((0,-1,0)))
  LOAD.setdefault('bow',{})[ix]=(bow,tip,.155 if gone or u<.28 else pull,1 if .285<=u<.62 else 2 if .62<=u<.65 else 0)
  yw=keys(u,[(0,-46),(.05,-46),(.155,-40),(.27,-52),(.46,-86),(.62,-93),(.66,-76),(.77,-60),(.97,-46)])
  ax=V3((-.05,.10,1)) if u>.27 else V3(keys(u,[(0,(-.05,-.9,.3)),(.10,(.2,-.5,.8)),(.16,(.25,-.2,.9)),(.27,(-.05,.10,1))],wrap=False))
  return dict(quiver=(ease(u,.126,.147)*(1-ease(u,.188,.222)),.30*ease(u,.158,.205)),hip=keys(u,[(0,(-.01,.02,-.045)),(.14,(-.01,.045,-.050)),(.27,(-.01,-.015,-.060)),(.36,(-.01,.010,-.085)),(.46,(-.01,.045,-.115)),(.62,(-.01,.050,-.120)),(.66,(-.01,.035,-.095)),(.80,(-.01,.02,-.050))]),pelvis=(0,keys(u,[(0,0),(.27,0),(.46,-3),(.62,-4),(.80,0)]),keys(u,[(0,-60),(.14,-56),(.27,-62),(.46,-76),(.62,-78),(.66,-72),(.82,-60)])),chest=(keys(u,[(0,2),(.155,-5),(.27,3),(.62,1),(.66,-2),(.97,2)]),keys(u,[(0,0),(.155,-5),(.27,0),(.97,0)]),yw),head=(keys(u,[(0,6),(.155,8),(.25,12),(.36,2),(.62,2),(.97,6)]),0,keys(u,[(0,-10),(.155,-16),(.25,-22),(.36,-6),(.97,-10)])),
   feet={'Left':(.05,-.26+.13*(1-ease(u,.20,.285)*(1-ease(u,.80,.93))),-52,0,.040*sin(pi*max(0,min(1,(u-.20)/.085)))+.035*sin(pi*max(0,min(1,(u-.80)/.13)))),'Right':(-.03,.27,-92,0)},Left=(bow,A,(-.10,-1,.02),(.55,.15,-.75)),Right=(h_,ax if .275<=u<.635 else V3((0,0,0)),V3((.05,-1,.02)).lerp(V3(RC.get('draw_out',(.3,-1,-.12))),ease(u,.36,.44)) if .275<=u<.635 else V3((.55,-.45,.6)),V3(keys(u,[(0,(-.6,.8,-.6)),(.03,(-.6,.8,-.6)),(.12,(-.80,.25,.45)),(.23,(-.80,.25,.45)),(.31,(-.8,.55,-.10)),(.36,(-.8,.55,-.10)),(.43,tuple(RC.get('draw_elbow',(-1.4,.8,.2)))),(.62,tuple(RC.get('draw_elbow',(-1.4,.8,.2)))),(.70,(-1.4,.8,.15)),(.90,(-.6,.8,-.6))]))))
 out=staged(n,f);at=lambda u:next(i for i in range(n) if warp(i/n)>=u)
 for m,b,J in[(at(.635),b,round(.42/SEC_*n)) for b in('RightShoulder','RightArm','RightForeArm','RightHand')]:              # the hand glides out of its hold on the string, it does not switch
  d2=out[m-1][0][b]@out[m-2][0][b].inverted();D=(d2@out[m-1][0][b])@out[m][0][b].inverted()
  if D.w<0:D.negate()
  for k in range(J):
   q=out[(m+k)%n][0];q[b]=Q().slerp(D,1-ease(k/J,0,1))@q[b]
 m=at(.275);J=round(.34/SEC_*n)                                               # and turns towards the string on its way there
 for b in('RightForeArm','RightHand'):
  D=out[m][0][b]@out[m-1][0][b].inverted()
  if D.w<0:D.negate()
  for k in range(J):q=out[m-1-k][0];q[b]=Q().slerp(D,1-ease(k/J,0,1))@q[b]
 return out,0,SEC_
def make_idle(n):
 L,step,sec=recorded(IDLE,n)
 for q,h in L:lean(q,*RC.get('stoop',(0,0,0)));swing_clear(q,h,-3)
 return settle(plant(settle(L),0)),0,sec
MAKE={'walk':make_walk,'basket':make_basket,'carry':make_carry,'beam':make_carry,'hammer':make_hammer,'strike':make_strike,'shoot':make_shoot,'idle':make_idle,'die':make_take if RC.get('take') else make_die,'take':make_take}

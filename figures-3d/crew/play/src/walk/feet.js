// Feet on real ground: plants the heel or ball where it touched, follows slope and steps, lowers the hips to reach.
import {Q,V,clamp,smooth,wrap} from './math.js';import {LEG,ID,twoBone,KNEE} from './skeleton.js';import {decay,spring} from './blend.js';
const TOE=.262,HEEL=.080;      // from the ankle to the ends of the boot, with a finger's breadth to spare
export class Feet{
  constructor(body,ground,normal,sole){this.sole=sole;this.fore=body.off[ID.toeL][2]+.006;this.body=body;this.ground=ground;this.normal=normal;this.base=0;this.bv=0;this.s=[0,1].map(()=>({lock:null,pivot:null,off:[0,0,0],ov:[0,0,0],e:[0,0,0],ev:[0,0,0],g:0,gv:0,n:[0,1,0],yo:0,ly:null,bad:0,step:0,lift:0}));this.first=true;this.reach=0;this.rv=0}
  pivotLocal(s,w){const h=this.body.heel,m=s?-1:1;return w==='heel'?[h[0]*m,h[1],h[2]]:null}
  pivot(F,s,w){if(w==='heel')return V.add(F.P[LEG[s][2]],Q.rot(F.G[LEG[s][2]],[0,this.body.heel[1],this.body.heel[2]]));return V.add(F.P[LEG[s][3]],Q.rot(F.G[LEG[s][3]],[0,this.body.heel[1]-this.body.off[ID.toeL][1],0]))}
  // support height under a foot placed at (x,z) with heading yaw: highest of heel, middle, ball
  under(x,z,yaw){const g=this.ground,s=Math.sin(yaw),c=Math.cos(yaw);return Math.max(g(x+s*this.fore,z+c*this.fore),g(x+s*.02,z+c*.02),g(x-s*.05,z-c*.05))}
  // pose is in root space; W={x,z,yaw}. Changes pose so that the feet fit the ground; returns the root height.
  solve(pose,W,con,dt,F,land=[null,null]){const b=this.body,iy=Q.yaw(-W.yaw),qy=Q.yaw(W.yaw);b.fk(pose,F);
    const world=p=>{const r=Q.rot(qy,p);return [r[0]+W.x,r[1],r[2]+W.z]},local=p=>Q.rot(iy,[p[0]-W.x,p[1],p[2]-W.z]);
    const want=[];this.dbg=[];
    // standing with a foot planted where the pose does not want it: take one small step to put it right. (sway: how far the hips lean on purpose, in the world; that is no reason to step)
    const both=con[0][0]&&con[0][1]&&con[1][0]&&con[1][1];const A=this.s[0],B=this.s[1];
    for(const S of [A,B]){if(S.step>0)S.step=Math.max(0,S.step-dt/(S.dur||.34));if(both&&!A.step&&!B.step&&S.err>.045)S.bad+=dt*(S.err>.12?3:1);else S.bad=Math.max(0,S.bad-dt*2)}
    if(this.calm!==false&&!A.step&&!B.step&&Math.max(A.bad,B.bad)>.30){const S=A.err>B.err?A:B;S.step=1;S.dur=.34;S.from=[S.off[0],S.off[2],S.yo];S.bad=0}
    for(let s=0;s<2;s++){const S=this.s[s],L=LEG[s];const ank=world(F.P[L[2]]);const heel=world(this.pivot(F,s,'heel')),ball=world(this.pivot(F,s,'ball'));
      const f=Q.rot(Q.mul(qy,F.G[L[2]]),[0,0,1]),yaw=Math.atan2(f[0],f[2]);
      let [ch,cb]=con[s];if(S.step>0){ch=cb=0}const low=Math.min(heel[1],ball[1]);if(low>.07){ch=cb=0}
      const vel=S.last?[(ank[0]-S.last[0])/dt,(ank[2]-S.last[2])/dt]:[0,0];S.last=ank;const dP=S.lastP?{heel:V.sub(heel,S.lastP[0]),ball:V.sub(ball,S.lastP[1])}:null;const pv0=S.lastP?Math.min(Math.hypot(ball[0]-S.lastP[1][0],ball[2]-S.lastP[1][2]),Math.hypot(heel[0]-S.lastP[0][0],heel[2]-S.lastP[0][2]))/dt:0;S.lastP=[heel,ball];
      // the recording says planted but the blend still carries the foot fast: not yet
      if(!S.lock&&pv0>1.1)ch=cb=0;
      // while a foot stays down the pivot goes heel -> ball, or ball -> heel when only the heel is left
      let piv=cb?'ball':ch?'heel':null;const P=piv==='heel'?heel:ball;
      if(this.first){S.g=this.under(ank[0],ank[2],yaw);S.foot=ank}
      if(piv){if(!S.lock||S.pivot!==piv){ // new plant: exactly where this point is shown now
          const now=S.lock&&S.disp?S.disp[piv]:S.disp&&dP?V.add(S.disp[piv],dP[piv]):V.add(P,S.off);S.lock=[now[0],now[2]];S.pivot=piv}
        const ox=S.lock[0]-P[0],oz=S.lock[1]-P[2];const d=Math.hypot(ox,oz);const O=this.s[1-s];const max=this.shuffle?(O.step>.25?.24:.09):O.step>.25?.26:.2;
        if(d>max){S.lock=null;S.pivot=null;S.step=1;S.dur=this.shuffle?.22:.24;S.from=[S.off[0],S.off[2],S.yo]}else{S.ov=[(ox-S.off[0])/dt*.0,0,(oz-S.off[2])/dt*.0];S.off[0]=ox;S.off[2]=oz}}
      else{S.lock=null;S.pivot=null}
      if(S.step>0)piv=null;
      // a planted foot keeps its heading too
      if(piv&&S.lock){if(S.ly==null)S.ly=yaw+S.yo;const y=wrap(S.ly-yaw);if(Math.abs(y)>.8&&S.step<=0){S.lock=null;S.pivot=null;S.ly=null;S.step=1;S.dur=.26;S.from=[S.off[0],S.off[2],S.yo];piv=null}else S.yo=y}else{S.ly=null;S.yo*=Math.exp(-dt/.09)}
      if(!S.lock){decay(S.off,S.ov,.09,dt)}
      if(S.step>0){const e=1-smooth(0,1,1-S.step),k=this.shuffle?-.45*(1-e):0;S.off[0]=S.from[0]*(e+k);S.off[2]=S.from[1]*(e+k);S.yo=S.from[2]*e}
      S.err=Math.hypot(S.off[0]+(this.sway?.[0]||0),S.off[2]+(this.sway?.[1]||0))+Math.abs(S.yo)*.16;S.lift=S.step>0?Math.sin(Math.PI*S.step)**2*.055:0;
      // What stands in the way where the boot is going to land: the riser in front of its toes or behind its heel, timbers at the pier's edge. During the swing it is led to a free place, a little shorter or longer.
      if(piv){S.e=[0,0,0];S.ev=[0,0,0];S.way=0}else{const to=[0,0,0],l=land[s];if(l){const hs=Math.sin(l.yaw),hc=Math.cos(l.yaw),px=l.x+S.off[0]*.3,pz=l.z+S.off[2]*.3,at=(d,q=0)=>[px+hs*d+hc*q,pz+hc*d-hs*q],gm=this.ground(...at(.02)),up=d=>this.ground(...at(d))>gm+.04;let o=0;
          if(up(TOE)){let back=.01,fwd=.01;while(back<.26&&up(TOE-back))back+=.01;while(fwd<.24&&!up(fwd+.02))fwd+=.01;S.way||=back<=.17||back<fwd+.05?1:-1;o=S.way>0?Math.min(back,.25):-Math.min(fwd,.22)}else if(up(-HEEL)){o=-.01;while(o>-.16&&up(-HEEL-o))o-=.01}to[0]=-hs*o;to[2]=-hc*o;
          if(this.sole)for(const [d,q] of [[TOE,0],[TOE-.05,.05],[TOE-.05,-.05],[-HEEL,0]]){const p=at(d,q),r=this.sole(p[0]+to[0],p[1]+to[2]);if(r){to[0]+=r[0];to[2]+=r[1]}}}
        for(const i of [0,2])[S.e[i],S.ev[i]]=spring(S.e[i],S.ev[i],to[i],.05,dt)}
      if(!piv&&this.sole){const hs=Math.sin(yaw+S.yo),hc=Math.cos(yaw+S.yo);for(const [d,q] of [[TOE,0],[TOE-.05,.05],[TOE-.05,-.05],[-HEEL,0]]){const r=this.sole(ank[0]+S.off[0]+S.e[0]+hs*d+hc*q,ank[2]+S.off[2]+S.e[2]+hc*d-hs*q);if(r){S.e[0]+=r[0];S.e[2]+=r[1]}}}
      const X=ank[0]+S.off[0]+S.e[0],Z=ank[2]+S.off[2]+S.e[2];
      // ground under this foot: planted = where it stands; swinging = also look ahead so the toe clears the next step
      let g=this.under(X,Z,yaw);const sp=Math.hypot(vel[0],vel[1]);
      if(!piv){const l=land[s];
        if(l){ // the way to where it will land, and not a step further
          const lx=l.x+S.e[0],lz=l.z+S.e[2];let m=g;for(const t of [.25,.5,.75,1])m=Math.max(m,this.under(X+(lx-X)*t,Z+(lz-Z)*t,yaw+wrap(l.yaw-yaw)*t));g+=(m-g)*smooth(30,17,l.k)}
        else{const la=.20;g=Math.max(g,this.under(X+vel[0]*la,Z+vel[1]*la,yaw),this.under(X+vel[0]*la*.66,Z+vel[1]*la*.66,yaw),this.under(X+vel[0]*la*.33,Z+vel[1]*la*.33,yaw))}
        const ts=Math.sin(yaw+S.yo),tc=Math.cos(yaw+S.yo),q=l?Math.min(TOE+.02+Math.min(sp,4)*.062,Math.max(0,(l.x+S.e[0]-X)*ts+(l.z+S.e[2]-Z)*tc)+TOE-.02):TOE;g=Math.max(g,this.ground(X+ts*q,Z+tc*q))}
      const up=g>S.g;if(piv&&Math.abs(g-S.g)<.004){S.g=g;S.gv=0}else{const g0=S.g,v0=S.gv;[S.g,S.gv]=spring(S.g,S.gv,g,piv?.03:up?.040:.075,dt);if(!piv&&S.gv-v0>1.7){S.gv=v0+1.7;S.g=g0+S.gv*dt}}
      const n=this.normal(X,Z);S.n=V.norm(V.lerp(S.n,n,1-Math.exp(-dt/(piv?.03:.07))));
      // swinging feet clear the ground instead of scuffing it
      const wy=S.lastYaw==null?0:Math.abs(wrap(yaw-S.lastYaw))/dt;S.lastYaw=yaw;S.wy=(S.wy||0)+(wy-(S.wy||0))*(1-Math.exp(-dt/.05));      // a boot that turns is lifted, too
      const cl=piv?0:Math.max(0,Math.max(.014*smooth(.3,1.3,Math.hypot(...vel)),.024*smooth(.4,1.6,S.wy))-Math.min(heel[1],ball[1]));S.cl=(S.cl||0)+(cl-(S.cl||0))*(1-Math.exp(-dt/(cl>(S.cl||0)?(S.wy>.6?.030:.02):.045)));
      if(piv)S.lp=piv;const useBall=(piv||S.lp)!=='heel';want[s]={low:Math.min(heel[1],ball[1]),ank:[X,ank[1]+S.cl,Z],yaw,piv,f,rel:V.sub(useBall?this.pivot(F,s,'ball'):this.pivot(F,s,'heel'),F.P[L[2]])}}
    // hips: ride between the two feet, nearer the lower one; quick enough for steps, smooth enough not to bob
    const g0=this.s[0].g,g1=this.s[1].g,lo=Math.min(g0,g1),hi=Math.max(g0,g1);const w0=want[0].piv?1:.35,w1=want[1].piv?1:.35;const tgt=lo*.45+.55*(g0*w0+g1*w1)/(w0+w1);
    if(this.first){this.base=tgt;this.bv=0}else [this.base,this.bv]=spring(this.base,this.bv,tgt,.12,dt);
    // targets in root space (root height = base)
    // on level ground the legs may straighten almost fully; on steps and slopes they keep more bend, so that no knee snaps
    {const rough=Math.abs(g0-g1)>.015||Math.min(this.s[0].n[1],this.s[1].n[1])<.9985;this.flex=(this.flex??1)+((rough?0:1)-(this.flex??1))*(1-Math.exp(-dt/(rough?.07:.25)))}
    let drop=0,rise=1;const T=[];
    for(let s=0;s<2;s++){const S=this.s[s],w=want[s],L=LEG[s];
      // tilt the sole with the ground; the ankle turns about the pivot
      const tilt=Q.between([0,1,0],S.n),lt=Q.mul(Q.mul(iy,tilt),qy);const turn=Q.mul(lt,Q.yaw(S.yo));const G=Q.mul(turn,F.G[L[2]]);
      const h=w.ank[1]+S.lift;const contactY=S.g;
      const before=w.rel,after=Q.rot(turn,w.rel);const t=local([w.ank[0],0,w.ank[2]]);
      const a=[t[0]+(before[0]-after[0]),h+contactY-this.base+(before[1]-after[1]),t[2]+(before[2]-after[2])];
      // slope under the foot centre: S.g is the max sample, on a slope use the height at the pivot instead
      const sw=smooth(0,.014,1-S.n[1]);if(sw>0){const pw=world([a[0]+after[0],0,a[2]+after[2]]);a[1]+=(this.ground(pw[0],pw[2])-contactY)*sw}
      // nothing of the sole goes under the ground
      {const hp=V.add(a,Q.rot(G,[0,b.heel[1],b.heel[2]])),bp=V.add(a,w.rel===null?after:Q.rot(turn,V.sub(this.pivot(F,s,'ball'),F.P[L[2]])));let up=0;for(const q of [hp,bp]){const g=world([q[0],0,q[2]]);up=Math.max(up,this.ground(g[0],g[2])-this.base-q[1])}if(up>0&&up<.12)a[1]+=up}
      T[s]=a;S.G=G;const hip=F.P[L[0]],d=V.sub(a,hip),r=Math.hypot(d[0],d[2]),R=b.legLen*(.974+.0235*this.flex);{ // the hips come down before the foot lands, not after
        const k=w.piv?1:1-smooth(.03,.17,w.low);const need=-d[1];const can=Math.sqrt(Math.max(.01,R*R-r*r));drop=Math.max(drop,(need-can)*k);const R2=b.legLen*.993;rise=Math.min(rise,w.piv?Math.sqrt(Math.max(.01,R2*R2-r*r))-need:0)}}
    // who has come to a stand straightens his knees, whatever the recorded person did
    const tall=(this.tall||0)*this.flex*clamp(rise,0,.08);[this.reach,this.rv]=spring(this.reach,this.rv,clamp(drop,0,.35)-(drop>0?0:tall),.036,dt);
    if(Math.abs(this.reach)>1e-4){pose.p=[pose.p[0],pose.p[1]-this.reach,pose.p[2]];b.fk(pose,F)}
    for(let s=0;s<2;s++){const L=LEG[s];this.T=T;this.dl=V.len(V.sub(T[s],F.P[L[0]]));this.s[s].tl=this.dl;twoBone(b,pose,F,L.slice(0,3),T[s],{hint:KNEE,soft:.968+.024*this.flex});
      pose.q[L[2]]=Q.mul(Q.inv(F.G[L[1]]),this.s[s].G);F.G[L[2]]=this.s[s].G;F.G[L[3]]=Q.mul(F.G[L[2]],pose.q[L[3]]);F.P[L[3]]=V.add(F.P[L[2]],Q.rot(F.G[L[2]],b.off[L[3]]));S0(this.s[s],this,F,s,world);this.dbg[s]={piv:want[s].piv,off:Math.hypot(this.s[s].off[0],this.s[s].off[2])}}
    this.first=false;return this.base}
}
const S0=(S,feet,F,s,world)=>{S.disp={heel:world(feet.pivot(F,s,'heel')),ball:world(feet.pivot(F,s,'ball'))}};

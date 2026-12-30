// The one skeleton the movement library is written for: 22 joints, +Z forward, +Y up, bind = identity rotations.
import {Q,V,clamp} from './math.js';
export const JOINTS=['hips','spine','chest','chest2','neck','head','clavL','armL','foreL','handL','clavR','armR','foreR','handR','thighL','shinL','footL','toeL','thighR','shinR','footR','toeR'];
export const PARENT=[-1,0,1,2,3,4,3,6,7,8,3,10,11,12,0,14,15,16,0,18,19,20];
export const ID=Object.fromEntries(JOINTS.map((n,i)=>[n,i]));
export const LEG=[[ID.thighL,ID.shinL,ID.footL,ID.toeL],[ID.thighR,ID.shinR,ID.footR,ID.toeR]];
export const ARM=[[ID.clavL,ID.armL,ID.foreL,ID.handL],[ID.clavR,ID.armR,ID.foreR,ID.handR]];
export const MIRROR=JOINTS.map(n=>ID[n.endsWith('L')?n.slice(0,-1)+'R':n.endsWith('R')?n.slice(0,-1)+'L':n]);
// A body = bone offsets in metres plus the sole points of the shoe.
export class Body{
  constructor(offsets,sole){this.off=offsets;Object.assign(this,sole);
    this.thigh=V.len(offsets[ID.shinL]);this.shin=V.len(offsets[ID.footL]);this.legLen=this.thigh+this.shin;
    this.ankle=this.heel[1]*-1;                       // height of ankle over the sole
    this.hipDrop=-offsets[ID.thighL][1];this.bindHip=this.legLen+this.ankle+this.hipDrop;
  }
  fk(pose,out={G:[],P:[]}){const {G,P}=out;for(let i=0;i<22;i++){const p=PARENT[i];if(p<0){G[i]=pose.q[i];P[i]=pose.p}else{G[i]=Q.mul(G[p],pose.q[i]);P[i]=V.add(P[p],Q.rot(G[p],this.off[i]))}}return out}
}
export const KNEE=[0,0,1]; // knees always prefer to bend forwards
export const clonePose=a=>({p:a.p.slice(),q:a.q.map(x=>x.slice())});
// Two-bone IK. Keeps the bend plane the pose already has. f = fk result (kept in step), chain=[root,mid,end]
export function twoBone(body,pose,f,chain,target,{pole=null,hint=null,soft=0.985,keepEnd=true}={}){
  const [a,b,c]=chain;const A=f.P[a],B=f.P[b],C=f.P[c],Gc=f.G[c];
  const l1=V.len(body.off[b]),l2=V.len(body.off[c]);let d=V.sub(target,A);let L=V.len(d);const max=(l1+l2);
  // soft reach: approach full extension smoothly instead of snapping straight
  const s0=max*soft,sr=max-s0;if(L>s0)L=s0+sr*(1-Math.exp(-(L-s0)/sr));L=clamp(L,Math.abs(l1-l2)+1e-3,max*0.9995);
  const dir=V.norm(d);
  let ab=V.sub(B,A);let bend=pole?pole:hint?V.add(ab,V.mul(Q.rot(f.G[a],hint),.35)):ab;bend=V.sub(bend,V.mul(dir,V.dot(bend,dir)));
  if(V.len(bend)<1e-4){bend=Q.rot(f.G[a],[0,0,1]);bend=V.sub(bend,V.mul(dir,V.dot(bend,dir)))}bend=V.norm(bend);
  const ca=clamp((l1*l1+L*L-l2*l2)/(2*l1*L),-1,1),sa=Math.sqrt(1-ca*ca);
  const nB=V.add(A,V.add(V.mul(dir,l1*ca),V.mul(bend,l1*sa))),nC=V.add(A,V.mul(dir,L));
  let Ga=Q.mul(Q.between(V.norm(ab),V.norm(V.sub(nB,A))),f.G[a]);
  const cc=V.norm(V.sub(C,B)),swing=Q.between(V.norm(ab),V.norm(V.sub(nB,A)));
  let Gb=Q.mul(Q.mul(Q.between(Q.rot(swing,cc),V.norm(V.sub(nC,nB))),swing),f.G[b]);
  Ga=Q.norm(Ga);Gb=Q.norm(Gb);const Pg=PARENT[a]<0?[0,0,0,1]:f.G[PARENT[a]];
  pose.q[a]=Q.mul(Q.inv(Pg),Ga);pose.q[b]=Q.mul(Q.inv(Ga),Gb);
  f.G[a]=Ga;f.G[b]=Gb;f.P[b]=nB;f.P[c]=nC;
  if(keepEnd)pose.q[c]=Q.mul(Q.inv(Gb),Gc);else f.G[c]=Q.mul(Gb,pose.q[c]);
  // children of the end joint
  for(let i=c+1;i<22&&PARENT[i]>=c;i++){f.G[i]=Q.mul(f.G[PARENT[i]],pose.q[i]);f.P[i]=V.add(f.P[PARENT[i]],Q.rot(f.G[PARENT[i]],body.off[i]))}
  return nC;
}

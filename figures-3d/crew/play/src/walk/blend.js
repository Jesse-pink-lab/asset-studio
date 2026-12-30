// Inertial blending: after a cut the old motion lives on as an offset that dies out; position and velocity stay continuous.
import {Q,V} from './math.js';
const D=h=>4*0.6931/h/2;
export function decay(x,v,h,dt){const y=D(h),e=Math.exp(-y*dt);for(let i=0;i<3;i++){const j=v[i]+x[i]*y;x[i]=e*(x[i]+j*dt);v[i]=e*(v[i]-j*y*dt)}}
export function spring(x,v,g,h,dt){const y=D(h),e=Math.exp(-y*dt),j0=x-g,j1=v+j0*y;return [e*(j0+j1*dt)+g,e*(v-j1*y*dt)]}
export class Inertial{
  constructor(){this.r=Array.from({length:22},()=>[0,0,0]);this.w=Array.from({length:22},()=>[0,0,0]);this.p=[0,0,0];this.pv=[0,0,0];
    this.half=Array.from({length:22},(_,j)=>j>=14?.085:j>=6?.13:.11)}
  // from/fromV: what was shown and how it moved; to/toV: the new motion
  cut(from,prev,to,toNext,dt){this.slow=1;for(let j=0;j<22;j++){const o=Q.log(Q.mul(from.q[j],Q.inv(to.q[j])));const va=Q.log(Q.mul(from.q[j],Q.inv(prev.q[j]))),vb=Q.log(Q.mul(toNext.q[j],Q.inv(to.q[j])));this.r[j]=o;this.w[j]=[0,1,2].map(i=>Math.max(-22,Math.min(22,(va[i]-vb[i])/dt)))}
    this.p=V.sub(from.p,to.p);this.pv=V.mul(V.sub(V.sub(from.p,prev.p),V.sub(toNext.p,to.p)),1/dt)}
  apply(pose,dt){for(let j=0;j<22;j++){decay(this.r[j],this.w[j],this.half[j]*(this.slow||1),dt);const r=this.r[j];if(r[0]*r[0]+r[1]*r[1]+r[2]*r[2]>1e-9)pose.q[j]=Q.norm(Q.mul(Q.exp(r),pose.q[j]))}
    decay(this.p,this.pv,.11*(this.slow||1),dt);pose.p=V.add(pose.p,this.p);return pose}
}

// The movement library: quantised poses, root track and contacts for many takes, plus the mirrored copy of each.
// Everything is in the proportions of the reference body; a character of another size passes `k` (leg ratio).
import {Q,V,wrap} from './math.js';import {MIRROR,ID,LEG,Body} from './skeleton.js';
export class Library{
  constructor(meta,buf,body){this.meta=meta;this.n=meta.n;const n=this.n;let o=0;
    this.root=new Float32Array(buf,o,n*3);o+=n*12;this.hip=new Int16Array(buf,o,n*3);o+=n*6;this.rot=new Int16Array(buf,o,n*66);o+=n*132;this.con=new Uint8Array(buf,o,n);
    this.clips=meta.clips;this.clipOf=new Uint16Array(n);this.clips.forEach((c,i)=>this.clipOf.fill(i,c.start,c.start+c.len));
    this.body=body;this.buildFeatures()}
  clip(name){return this.clips.find(c=>c.name===name)}
  // frame ids: 0..n-1 as recorded, n..2n-1 mirrored
  pose(id){const m=id>=this.n,i=m?id-this.n:id;const q=new Array(22);
    for(let j=0;j<22;j++){const s=i*66+(m?MIRROR[j]:j)*3;let x=this.rot[s]/32767,y=this.rot[s+1]/32767,z=this.rot[s+2]/32767;const w=Math.sqrt(Math.max(0,1-x*x-y*y-z*z));q[j]=m?[x,-y,-z,w]:[x,y,z,w]}
    const h=i*3;return {p:[this.hip[h]/16000*(m?-1:1),this.hip[h+1]/16000,this.hip[h+2]/16000],q}}
  // pose between frames
  sample(t){const a=Math.floor(t),f=t-a;const A=this.pose(a);if(f<1e-3)return A;const b=this.next(a);if(b===a)return A;const B=this.pose(b);return {p:V.lerp(A.p,B.p,f),q:A.q.map((q,j)=>Q.slerp(q,B.q[j],f))}}
  next(id){const m=id>=this.n?this.n:0,i=id-m,c=this.clips[this.clipOf[i]];return i+1<c.start+c.len?id+1:id}
  left(id){const i=id%this.n,c=this.clips[this.clipOf[i]];return c.start+c.len-1-i}
  contacts(id){const m=id>=this.n,c=this.con[id%this.n];const L=[c&1,(c>>1)&1],R=[(c>>2)&1,(c>>3)&1];return m?[R,L]:[L,R]}
  // root change from frame id to id+k in the root frame of id; past the end of a take the last velocity goes on
  delta(id,k){const m=id>=this.n,i=id%this.n,c=this.clips[this.clipOf[i]],end=c.start+c.len-1;const R=this.root;let j=i+k,ex=0;if(j>end){ex=j-end;j=end}
    let x=R[j*3]-R[i*3],z=R[j*3+1]-R[i*3+1],y=R[j*3+2]-R[i*3+2];
    if(ex){const e=Math.max(c.start,end-6);const w=(end-e)||1;x+=(R[end*3]-R[e*3])/w*ex;z+=(R[end*3+1]-R[e*3+1])/w*ex}
    const a=-R[i*3+2],s=Math.sin(a),co=Math.cos(a);const lx=co*x+s*z,lz=-s*x+co*z;return m?[-lx,lz,-y]:[lx,lz,y]}
  buildFeatures(){const n=this.n,D=27;this.D=D;const F=this.F=new Float32Array(2*n*D);const foot=[new Float32Array(n*3),new Float32Array(n*3)];
    for(let i=0;i<n;i++){const f=this.body.fk(this.pose(i));for(let s=0;s<2;s++)foot[s].set(f.P[LEG[s][3]],i*3)}
    const put=(id,i,m)=>{const o=id*D;const c=this.clips[this.clipOf[i]];const j=Math.min(i+1,c.start+c.len-1),h=j===i?i-1:i,g=h+1;const d=this.delta(h,1);
      const sg=m?-1:1;for(let s=0;s<2;s++){const ft=foot[m?1-s:s];for(let k=0;k<3;k++)F[o+s*3+k]=ft[i*3+k]*(k===0?sg:1);
        // foot velocity in the root frame, root motion included
        const a=[ft[h*3],ft[h*3+1],ft[h*3+2]],b=Q.rot(Q.yaw(d[2]),[ft[g*3],ft[g*3+1],ft[g*3+2]]);F[o+6+s*3]=(b[0]+d[0]-a[0])*60*sg;F[o+7+s*3]=(b[1]-a[1])*60;F[o+8+s*3]=(b[2]+d[1]-a[2])*60}
      const H=this.hip;F[o+12]=((H[g*3]-H[h*3])/16000+d[0])*60*sg;F[o+13]=(H[g*3+1]-H[h*3+1])/16000*60;F[o+14]=((H[g*3+2]-H[h*3+2])/16000+d[1])*60;
      [20,40,60].forEach((k,q)=>{const t=this.delta(i,k);F[o+15+q*2]=t[0]*sg;F[o+16+q*2]=t[1];F[o+21+q*2]=Math.sin(t[2])*sg;F[o+22+q*2]=Math.cos(t[2])})};
    for(let i=0;i<n;i++){put(i,i,false);put(i+n,i,true)}
    // normalise per group, then weight
    const groups=[[0,6,.9],[6,12,.9],[12,15,1.1],[15,21,1.5],[21,27,1.6]];this.scale=new Float32Array(D);this.mean=new Float32Array(D);
    for(const [a,b,w] of groups){let v=0;for(let d=a;d<b;d++){let m=0;for(let i=0;i<2*n;i++)m+=F[i*D+d];m/=2*n;this.mean[d]=m;let s=0;for(let i=0;i<2*n;i++)s+=(F[i*D+d]-m)**2;v+=s/(2*n)/(b-a)}const sd=Math.sqrt(v);for(let d=a;d<b;d++)this.scale[d]=w/sd}
    for(let i=0;i<2*n;i++)for(let d=0;d<D;d++)F[i*D+d]=(F[i*D+d]-this.mean[d])*this.scale[d];
    this.sets={};for(const c of this.clips){(this.sets[c.set]??=[]).push([c.start,c.start+c.len-14],[c.start+n,c.start+n+c.len-14])}}
  normTraj(q){for(let d=15;d<27;d++)q[d]=(q[d]-this.mean[d])*this.scale[d];return q}
  cost(id,q){const F=this.F,o=id*27;let s=0;for(let d=0;d<27;d++){const e=F[o+d]-q[d];s+=e*e}return s}
  search(q,sets,cur=-1,played=null,now=0){const F=this.F,n=this.n;let best=Infinity,bi=-1;
    for(const name of sets)for(const [a,b] of this.sets[name])for(let i=a;i<b;i++){if(cur>=0&&i>cur-25&&i<cur+25)continue;if(played&&played[i%n]>now)continue;const o=i*27;let s=0;
      for(let d=15;d<27;d++){const e=F[o+d]-q[d];s+=e*e}if(s>=best)continue;for(let d=0;d<15;d++){const e=F[o+d]-q[d];s+=e*e}if(s<best){best=s;bi=i}}
    return {id:bi,cost:best}}
}

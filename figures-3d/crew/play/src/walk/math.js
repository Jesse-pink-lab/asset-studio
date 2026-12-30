// Small quaternion [x,y,z,w] and vector [x,y,z] helpers. No dependencies.
export const Q={
 mul(a,b){return [a[3]*b[0]+a[0]*b[3]+a[1]*b[2]-a[2]*b[1],a[3]*b[1]-a[0]*b[2]+a[1]*b[3]+a[2]*b[0],a[3]*b[2]+a[0]*b[1]-a[1]*b[0]+a[2]*b[3],a[3]*b[3]-a[0]*b[0]-a[1]*b[1]-a[2]*b[2]]},
 inv(a){return [-a[0],-a[1],-a[2],a[3]]},
 rot(q,v){const [x,y,z,w]=q,tx=2*(y*v[2]-z*v[1]),ty=2*(z*v[0]-x*v[2]),tz=2*(x*v[1]-y*v[0]);return [v[0]+w*tx+y*tz-z*ty,v[1]+w*ty+z*tx-x*tz,v[2]+w*tz+x*ty-y*tx]},
 axis(ax,ang){const s=Math.sin(ang/2);return [ax[0]*s,ax[1]*s,ax[2]*s,Math.cos(ang/2)]},
 between(a,b){const d=a[0]*b[0]+a[1]*b[1]+a[2]*b[2];const c=[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];return Q.norm([c[0],c[1],c[2],1+d])},
 norm(q){const l=Math.hypot(...q)||1;return q.map(x=>x/l)},
 slerp(a,b,t){let d=a[0]*b[0]+a[1]*b[1]+a[2]*b[2]+a[3]*b[3];if(d<0){b=b.map(x=>-x)}return Q.norm(a.map((x,i)=>x+(b[i]-x)*t))},
 yaw(y){return [0,Math.sin(y/2),0,Math.cos(y/2)]},
 log(q){let s=q[3]<0?-1:1;const v=[q[0]*s,q[1]*s,q[2]*s],l=Math.hypot(...v);const a=2*Math.atan2(l,q[3]*s);return l<1e-9?[0,0,0]:v.map(x=>x/l*a)},
 exp(v){const a=Math.hypot(...v);return a<1e-9?[0,0,0,1]:Q.axis(v.map(x=>x/a),a)}
};
export const V={add:(a,b)=>[a[0]+b[0],a[1]+b[1],a[2]+b[2]],sub:(a,b)=>[a[0]-b[0],a[1]-b[1],a[2]-b[2]],mul:(a,s)=>[a[0]*s,a[1]*s,a[2]*s],len:a=>Math.hypot(a[0],a[1],a[2]),norm:a=>{const l=Math.hypot(a[0],a[1],a[2])||1;return[a[0]/l,a[1]/l,a[2]/l]},dot:(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2],cross:(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]],lerp:(a,b,t)=>a.map((x,i)=>x+(b[i]-x)*t)};
export const clamp=(x,a,b)=>x<a?a:x>b?b:x;
export const wrap=a=>a-2*Math.PI*Math.round(a/(2*Math.PI));
export const smooth=(a,b,x)=>{x=clamp((x-a)/(b-a),0,1);return x*x*(3-2*x)};

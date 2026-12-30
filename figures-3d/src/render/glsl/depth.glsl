// Clay stores depth reversed: 1 at the near plane, 0 at the far one.
uniform sampler2D tDepth;
uniform vec4 uProj; // tan(half fov) * aspect, tan(half fov), near, far
uniform vec2 uTexel;
varying vec2 vUv;
float linearZ(vec2 uv) { float d = texture2D(tDepth, uv).r; return uProj.z * uProj.w / (d * (uProj.w - uProj.z) + uProj.z); }
vec3 viewAt(vec2 uv) { float z = linearZ(uv); return vec3((uv * 2.0 - 1.0) * uProj.xy * z, -z); }
float ign(vec2 p) { return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715)))); }

// The light of the owner's picture: a low golden sun behind his right shoulder, a soft grey-green sky, and what the ground throws back.
import * as THREE from 'three';
export const SUN = { dir: new THREE.Vector3(-0.565, 0.37, -0.74).normalize(), colour: new THREE.Color(1.0, 0.71, 0.41), power: 14 };
export const SKY = /* glsl */`
float grain(vec2 p){ return fract(sin(dot(p, vec2(41.31, 289.17))) * 43758.5453); }
float veil(vec2 p){ vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f); return mix(mix(grain(i), grain(i + vec2(1, 0)), f.x), mix(grain(i + vec2(0, 1)), grain(i + vec2(1, 1)), f.x), f.y); }
vec3 skyColour(vec3 d, vec3 sun, float glow){
  float up = d.y, s = max(dot(d, sun), 0.0);
  vec3 top = vec3(0.335, 0.405, 0.418), low = vec3(0.515, 0.560, 0.548), under = vec3(0.400, 0.355, 0.300);
  vec3 c = mix(low, top, smoothstep(0.0, 0.75, up)); c = mix(c, under, smoothstep(0.02, -0.25, up));
  // thin high cloud, drawn out along the horizon
  if (up > .015) { vec2 q = d.xz / (up + .16) * vec2(.55, 1.5); float a = 0.0, k = .5; for (int i = 0; i < 5; i++) { a += k * veil(q); q = mat2(1.6, 1.2, -1.2, 1.6) * q + 7.3; k *= .5; } float m = smoothstep(.42, .80, a) * smoothstep(.015, .16, up) * (1.0 - .45 * smoothstep(.45, 1.0, up)); vec3 lit = mix(vec3(.61, .635, .625), vec3(1.05, .86, .66), pow(s, 3.0) * .8); c = mix(c, lit, m * .62); }
  float haze = exp(-max(up, 0.0) * 4.0);
  c += vec3(1.0, 0.62, 0.32) * (pow(s, 5.0) * 0.34 * haze + pow(s, 34.0) * 0.85 + pow(s, 420.0) * 7.0) * glow;
  return c;
}`;
export function sky(glow = 1) { return new THREE.ShaderMaterial({ side: THREE.BackSide, depthWrite: false, toneMapped: false, uniforms: { sun: { value: SUN.dir }, glow: { value: glow }, soft: { value: 0 } }, vertexShader: `varying vec3 d; void main(){ d = (modelMatrix * vec4(position, 0.0)).xyz; gl_Position = projectionMatrix * vec4(mat3(viewMatrix) * d, 1.0); gl_Position.z = gl_Position.w * 0.99999; }`, fragmentShader: `varying vec3 d; uniform vec3 sun; uniform float glow; ${SKY} void main(){ gl_FragColor = vec4(skyColour(normalize(d), sun, glow), 1.0); }` }) }
// The studio wall of the owner's picture for comparisons, and a big soft light from the front right that fills his face.
export function environment(renderer, front = 1) {
  const s = new THREE.Scene(), ball = new THREE.Mesh(new THREE.SphereGeometry(50, 48, 32), sky(1)); s.add(ball);
  const panel = (x, y, z, w, h, c, p) => { const m = new THREE.Mesh(new THREE.PlaneGeometry(w, h), new THREE.MeshBasicMaterial({ color: new THREE.Color(...c).multiplyScalar(p), side: THREE.DoubleSide, toneMapped: false })); m.position.set(x, y, z); m.lookAt(0, 0, 0); s.add(m) };
  panel(-9, 7, 16, 18, 13, [1.0, 0.94, 0.86], 2.0 * front); panel(13, 4, 13, 9, 13, [0.93, 0.97, 1.0], .70 * front);
  const g = new THREE.PMREMGenerator(renderer), t = g.fromScene(s, 0.02, 0.1, 200).texture; g.dispose(); return t;
}
/** What rings and buckles mirror: a dark ground, a dull sky and a few bright windows, so that their round edges show. */
export function metalRoom(renderer) {
  const s = new THREE.Scene(); s.add(new THREE.Mesh(new THREE.SphereGeometry(50, 48, 32), new THREE.ShaderMaterial({ side: THREE.BackSide, toneMapped: false, vertexShader: `varying vec3 d; void main(){ d = position; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`, fragmentShader: `varying vec3 d; void main(){ float u = normalize(d).y; vec3 c = mix(vec3(.13, .10, .075), vec3(.46, .49, .48), smoothstep(-.12, .60, u)); c *= mix(.30, 1.0, smoothstep(-.50, .06, u)); vec3 e = normalize(d); c += vec3(.62, .57, .50) * smoothstep(.45, .98, e.z) * smoothstep(-.50, .55, e.y - e.x * .8); gl_FragColor = vec4(c, 1.0); }` })));
  for (const [x, y, z, w, h, c, p] of [[-9, 8, 15, 10, 9, [1, .94, .85], 5.2], [13, 3, 9, 3, 15, [.93, .97, 1], 3.4], [1, 16, 5, 17, 3, [1, .97, .92], 4.2], [-15, 5, -9, 5, 12, [1, .72, .42], 7], [2, -11, 9, 15, 3, [1, .70, .42], .7]]) { const m = new THREE.Mesh(new THREE.PlaneGeometry(w, h), new THREE.MeshBasicMaterial({ color: new THREE.Color(...c).multiplyScalar(p), side: THREE.DoubleSide, toneMapped: false })); m.position.set(x, y, z); m.lookAt(0, 0, 0); s.add(m) }
  const g = new THREE.PMREMGenerator(renderer), t = g.fromScene(s, .012, .1, 200).texture; g.dispose(); return t;
}
export function sunlight(power = 1, size = 1.35, map = 4096) {
  const l = new THREE.DirectionalLight(SUN.colour, SUN.power * power); l.position.copy(SUN.dir).multiplyScalar(8); l.castShadow = true; l.shadow.mapSize.set(map, map); const c = l.shadow.camera; c.left = c.bottom = -size; c.right = c.top = size; c.near = 1; c.far = 18; l.shadow.bias = -0.00007; l.shadow.normalBias = 0.0016; l.shadow.radius = 3.2; return l;
}
/** What a bright wall of cloud in front of him gives: a soft light without a shadow of its own, from the front left and a little above the eyes, on the side of the sun as in the owner's picture. */
export const FILL = new THREE.Vector3(-.50, .34, .86);
export function softlight(power = 1) { const l = new THREE.DirectionalLight(new THREE.Color(1.0, .92, .84), .95 * power); l.position.copy(FILL).multiplyScalar(6); return l }

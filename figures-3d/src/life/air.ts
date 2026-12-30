// Everything that drifts: chimney smoke, forge sparks, spray at the wheel, pollen, butterflies, falling leaves and birds.
// Each kind is one instanced mesh whose whole motion is worked out in its vertex shader from the clock and a per-instance seed.
import { AdditiveBlending, BufferGeometry, DoubleSide, Float32BufferAttribute, InstancedMesh, Matrix4, NormalBlending, PlaneGeometry, ShaderMaterial, Vector3 } from "three";
import { scene } from "clay";
import { maps, sky } from "../render/globals";
import { hash1 } from "../world/noise";
import { BRIDGE, WHEEL } from "../world/layout";
import { marks } from "../world/town";

const uEye = { value: new Vector3() };
/** When the smith's hammer last landed. */
const uStrike = { value: -9 };
const common = { uTime: sky.uTime, uSunDir: sky.uSunDir, uSunColor: sky.uSunColor, uZenith: sky.uZenith, uHorizon: sky.uHorizon, uGround: sky.uGround, uEye, uStrike, tPuff: { value: maps.puff }, tTwig: { value: maps.twigs } };
// The instance matrix carries only a place (its translation) and three seeds (its diagonal, each offset by 0.1 to stay positive).
const head = `
uniform float uTime; uniform vec3 uEye;
varying vec2 vUv; varying float vA; varying float vS; varying vec3 vR; varying vec3 vU;
float h1(float x) { return fract(sin(x * 91.17) * 43758.5453); }
void seeds(out vec3 at, out vec3 s) { at = modelMatrix[3].xyz; s = vec3(length(modelMatrix[0].xyz), length(modelMatrix[1].xyz), length(modelMatrix[2].xyz)) - 0.1; }
void face(vec3 p, vec2 q, float turn) {
    vR = vec3(viewMatrix[0][0], viewMatrix[1][0], viewMatrix[2][0]); vU = vec3(viewMatrix[0][1], viewMatrix[1][1], viewMatrix[2][1]);
    float c = cos(turn), s = sin(turn); q = vec2(q.x * c - q.y * s, q.x * s + q.y * c);
    gl_Position = projectionMatrix * viewMatrix * vec4(p + vR * q.x + vU * q.y, 1.0);
}`;
const lit = `
uniform vec3 uSunDir; uniform vec3 uSunColor; uniform vec3 uZenith; uniform vec3 uHorizon; uniform sampler2D tPuff; uniform sampler2D tTwig;
varying vec2 vUv; varying float vA; varying float vS; varying vec3 vR; varying vec3 vU;`;

type Seed = { at: Vector3; a: number; b: number; c: number };
const m4 = new Matrix4();
function swarm(shape: BufferGeometry, list: Seed[], vert: string, frag: string, glow = false, solid = false): InstancedMesh {
    const mat = new ShaderMaterial({
        uniforms: common, side: DoubleSide, transparent: !solid, depthWrite: solid, blending: glow ? AdditiveBlending : NormalBlending,
        vertexShader: head + vert, fragmentShader: lit + frag,
    });
    const mesh = new InstancedMesh(shape, mat, list.length);
    list.forEach((s, i): void => { mesh.setMatrixAt(i, m4.makeScale(0.1 + s.a, 0.1 + s.b, 0.1 + s.c).setPosition(s.at.x, s.at.y, s.at.z)); });
    mesh.frustumCulled = false;
    mesh.castShadow = false;
    mesh.receiveShadow = false;
    scene.add(mesh);
    return mesh;
}
const quad = new PlaneGeometry(1, 1);

// ---- Smoke --------------------------------------------------------------------------------------------------------
const puffs: Seed[] = [];
for (const m of marks) {
    if (!m.name.includes(".smoke")) continue;
    const busy = m.name.startsWith("smithy") || m.name.startsWith("inn") ? 1 : 0.62, n = busy === 1 ? 30 : 22;
    for (let i = 0; i < n; i++) puffs.push({ at: m.at, a: i / n, b: busy, c: hash1(puffs.length * 1.7) });
}
swarm(quad, puffs, `
void main() {
    vec3 o, s; seeds(o, s);
    float t = fract(uTime / 17.0 + s.x + s.z * 0.03), gust = 0.8 + 0.35 * sin(uTime * 0.23 + o.x);
    vec3 p = o + vec3(0.94, 0.0, 0.34) * (t * 1.6 + t * t * 8.5) * gust + vec3(0.0, 0.15 + 6.4 * (1.0 - exp(-1.7 * t)), 0.0);
    p += vec3(sin(s.z * 40.0 + t * 7.0), 0.4 * sin(s.z * 23.0 + t * 9.0), cos(s.z * 31.0 + t * 6.0)) * (0.05 + 0.55 * t);
    float size = 0.38 + 3.1 * pow(t, 0.8);
    vA = smoothstep(0.0, 0.05, t) * pow(1.0 - t, 1.5) * 0.52 * s.y; vS = s.z;
    vec2 cell = vec2(step(0.5, fract(s.z * 7.0)), step(0.5, fract(s.z * 13.0)));
    vUv = (uv + cell) * 0.5;
    face(p, position.xy * size, 0.0);
}`, `
void main() {
    vec4 k = texture2D(tPuff, vUv); vec2 q = k.rg * 2.0 - 1.0;
    vec3 n = normalize(vR * q.x + vU * q.y + cross(vR, vU) * sqrt(max(0.05, 1.0 - dot(q, q))));
    float wrap = max(0.0, dot(n, uSunDir) * 0.6 + 0.4);
    vec3 c = vec3(0.5, 0.49, 0.48) * (mix(uHorizon, uZenith, n.y * 0.5 + 0.5) * 0.8 + uSunColor * wrap * 0.24);
    gl_FragColor = vec4(c * mix(0.75, 1.1, k.b), k.a * vA);
}`);

// ---- Spray at the foot of the wheel and under the spout, and a breath of mist on the race ---------------------------
const foot = new Vector3(WHEEL.x + 0.5, WHEEL.y - WHEEL.radius + 0.15, WHEEL.z), drops: Seed[] = [], haze: Seed[] = [];
for (let i = 0; i < 150; i++) drops.push({ at: i % 4 === 0 ? new Vector3(WHEEL.x - 0.2, WHEEL.y + WHEEL.radius + 0.1, WHEEL.z) : foot, a: hash1(i * 1.3), b: hash1(i * 2.9), c: hash1(i * 5.1) });
for (let i = 0; i < 9; i++) haze.push({ at: foot, a: i / 9, b: hash1(i * 3.1), c: hash1(i * 7.7) });
swarm(quad, drops, `
void main() {
    vec3 o, s; seeds(o, s);
    float life = 0.45 + 0.4 * s.y, n = floor(uTime / life + s.x * 7.0), t = fract(uTime / life + s.x * 7.0) * life, a = h1(n + s.z * 31.0), b = h1(n * 1.7 + s.x * 17.0), c = h1(n * 2.3 + s.y * 11.0);
    vec3 v = vec3(0.4 + 1.9 * a, 1.0 + 1.9 * b, (c - 0.5) * 1.5);
    vec3 p = o + vec3((b - 0.4) * 1.1, 0.0, (a - 0.5) * 1.15) + v * t - vec3(0.0, 4.9 * t * t, 0.0);
    vA = 0.75 * (1.0 - t / life); vS = c; vUv = uv;
    face(p, position.xy * vec2(0.016, 0.05) * (0.6 + c), 0.4 * v.x);
}`, `
void main() { vec2 q = vUv * 2.0 - 1.0; float a = smoothstep(1.0, 0.2, length(q)); gl_FragColor = vec4(uHorizon * 0.8 + uSunColor * 0.35, a * vA); }`);
swarm(quad, haze, `
void main() {
    vec3 o, s; seeds(o, s);
    float t = fract(uTime / 5.0 + s.x);
    vec3 p = o + vec3(t * 2.6 - 0.3, 0.2 + 0.9 * t, (s.y - 0.5) * 1.3);
    vA = sin(t * 3.14159) * 0.15; vS = s.z; vUv = (uv + vec2(step(0.5, s.y), step(0.5, s.z))) * 0.5;
    face(p, position.xy * (0.9 + 1.8 * t), 0.0);
}`, `
void main() { vec4 k = texture2D(tPuff, vUv); gl_FragColor = vec4(uHorizon * 0.75 + uSunColor * 0.16, k.a * vA); }`);

// ---- Pollen in the light, close to the viewer -----------------------------------------------------------------------
const motes: Seed[] = [];
for (let i = 0; i < 260; i++) motes.push({ at: new Vector3(), a: hash1(i * 1.1), b: hash1(i * 2.3), c: hash1(i * 3.7) });
swarm(quad, motes, `
void main() {
    vec3 o, s; seeds(o, s);
    vec3 box = vec3(22.0, 9.0, 22.0), drift = vec3(0.24, 0.05, 0.1) * uTime + 0.4 * vec3(sin(uTime * 0.4 + s.y * 40.0), sin(uTime * 0.6 + s.z * 30.0), cos(uTime * 0.35 + s.x * 50.0));
    vec3 p = uEye + (fract(s * vec3(1.0, 1.0, 1.0) + (drift - uEye) / box) - 0.5) * box;
    float d = distance(p, uEye);
    vA = smoothstep(0.7, 2.0, d) * smoothstep(11.0, 6.0, d) * (0.4 + 0.6 * sin(uTime * (0.7 + s.x) + s.y * 50.0)); vS = s.x; vUv = uv;
    face(p, position.xy * (0.012 + 0.014 * s.z), 0.0);
}`, `
void main() { float a = smoothstep(1.0, 0.0, length(vUv * 2.0 - 1.0)); gl_FragColor = vec4(uSunColor * 0.16 * a * max(vA, 0.0), 1.0); }`, true);

// ---- Butterflies over the flowers -----------------------------------------------------------------------------------
const wings = new BufferGeometry();
wings.setAttribute("position", new Float32BufferAttribute(new Float32Array([0, 0, -0.5, 1, 0, -0.75, 1, 0, 0.1, 0, 0, 0.35, 0, 0, -0.5, -1, 0, -0.75, -1, 0, 0.1, 0, 0, 0.35]), 3));
wings.setAttribute("uv", new Float32BufferAttribute(new Float32Array([0, 0, 1, 0, 1, 1, 0, 1, 0, 0, 1, 0, 1, 1, 0, 1]), 2));
wings.setIndex([0, 1, 2, 0, 2, 3, 4, 6, 5, 4, 7, 6]);
const patches = [[-14, 24], [8, 31], [18, 27], [-32, 22], [30, 30], [2, -34], [27, 9], [-46, 12]], flies: Seed[] = [];
for (let i = 0; i < 22; i++) { const p = patches[i % patches.length]; flies.push({ at: new Vector3(p[0] + 5 * hash1(i), 2.1 + 0.5 * hash1(i + 3), p[1] + 5 * hash1(i + 6)), a: hash1(i * 1.9), b: hash1(i * 4.3), c: hash1(i * 6.1) }); }
swarm(wings, flies, `
varying vec3 vC;
void main() {
    vec3 o, s; seeds(o, s);
    float t = uTime * (0.35 + 0.2 * s.x) + s.y * 40.0;
    vec3 p = o + vec3(2.4 * sin(t) + 0.9 * sin(t * 2.7), 0.35 * sin(t * 3.1) + 0.2 * sin(t * 7.0), 2.0 * cos(t * 0.8) + 0.8 * sin(t * 2.2));
    float hd = atan(2.4 * cos(t) + 2.43 * cos(t * 2.7), -1.6 * sin(t * 0.8) + 1.76 * cos(t * 2.2)), f = 0.25 + 1.0 * abs(sin(uTime * (9.0 + 3.0 * s.z) + s.x * 20.0));
    vec3 q = vec3(position.x * cos(f), abs(position.x) * sin(f), position.z) * 0.042; float c = cos(hd), n = sin(hd);
    q = vec3(q.x * c + q.z * n, q.y, q.z * c - q.x * n);
    vUv = uv; vA = 1.0; vS = s.z; vR = vec3(0.0); vU = vec3(0.0);
    vC = s.z < 0.35 ? vec3(0.8, 0.78, 0.66) : s.z < 0.6 ? vec3(0.85, 0.55, 0.08) : s.z < 0.8 ? vec3(0.2, 0.36, 0.75) : vec3(0.7, 0.2, 0.06);
    gl_Position = projectionMatrix * viewMatrix * vec4(p + q, 1.0);
}`, `
varying vec3 vC;
void main() { float edge = smoothstep(0.86, 0.95, max(vUv.x, abs(vUv.y - 0.5) * 2.0)); gl_FragColor = vec4(mix(vC, vC * 0.12, edge) * (uZenith * 0.5 + uHorizon * 0.35 + uSunColor * 0.4), 1.0); }`, false, true);

// ---- Leaves coming down from the trees that turned early ------------------------------------------------------------
const falls = [[-41.5, -15.5], [49.5, -16.5], [36.2, 19.6], [18.8, -39.5], [-22, -21.5], [29.8, -58.5]], loose: Seed[] = [];
for (let i = 0; i < 54; i++) { const p = falls[i % falls.length]; loose.push({ at: new Vector3(p[0] + 6 * (hash1(i) - 0.5), 2.6, p[1] + 6 * (hash1(i + 9) - 0.5)), a: hash1(i * 2.2), b: hash1(i * 3.4), c: hash1(i * 5.6) }); }
swarm(quad, loose, `
void main() {
    vec3 o, s; seeds(o, s);
    float life = 9.0 + 6.0 * s.y, t = fract(uTime / life + s.x), w = uTime * (1.6 + s.z) + s.x * 30.0;
    vec3 p = o + vec3(0.94, 0.0, 0.34) * t * 3.2 + vec3(0.5 * sin(w), 5.6 * (1.0 - t), 0.5 * cos(w * 0.8));
    vA = smoothstep(0.0, 0.06, t) * smoothstep(1.0, 0.94, t); vS = s.z; vUv = uv;
    face(p, position.xy * vec2(0.055 * (0.3 + 0.7 * abs(cos(w * 1.3))), 0.075), w);
}`, `
void main() { vec2 q = vUv * 2.0 - 1.0; if (abs(q.x) > (1.0 - q.y * q.y) * 0.75 || vA < 0.3) discard; vec3 c = mix(vec3(0.42, 0.2, 0.035), vec3(0.5, 0.34, 0.05), vS); gl_FragColor = vec4(c * (uHorizon * 0.5 + uSunColor * 0.45) * (1.0 - 0.4 * step(abs(q.x), 0.06)), 1.0); }`, false, true);

// ---- Rooks round the castle, swallows over the river ------------------------------------------------------------------
const bird = new BufferGeometry();
bird.setAttribute("position", new Float32BufferAttribute(new Float32Array([0, 0, 0.9, 0.12, 0, 0, 0, 0, -0.8, -0.12, 0, 0, 0.1, 0, 0.35, 1, 0, 0.05, 0.1, 0, -0.25, -0.1, 0, 0.35, -1, 0, 0.05, -0.1, 0, -0.25, 1.9, 0, -0.35, -1.9, 0, -0.35, 0.95, 0, -0.18, -0.95, 0, -0.18]), 3));
bird.setIndex([0, 1, 2, 0, 2, 3, 4, 5, 6, 7, 9, 8, 5, 10, 12, 5, 12, 6, 8, 13, 11, 8, 9, 13]);
const flight: Seed[] = [];
for (let i = 0; i < 26; i++) flight.push({ at: new Vector3(-34 + 30 * (hash1(i) - 0.5), 112 + 16 * hash1(i + 4), -350 + 40 * (hash1(i + 8) - 0.5)), a: hash1(i * 1.7), b: 0.9 + 0.3 * hash1(i * 2.1), c: 0.6 });
for (let i = 0; i < 12; i++) flight.push({ at: new Vector3(BRIDGE.x + 8 * (hash1(i + 20) - 0.5), 5 + 6 * hash1(i + 24), -4 + 26 * (hash1(i + 28) - 0.5)), a: hash1(i * 3.7), b: 0.13, c: 0.16 });
swarm(bird, flight, `
void main() {
    vec3 o, s; seeds(o, s);
    bool near = s.y < 0.5; float r = near ? 9.0 + 9.0 * s.x : 34.0 + 46.0 * s.x, w = near ? 0.62 : 0.11 + 0.05 * s.x, t = uTime * w + s.x * 40.0, wob = sin(t * 2.3 + s.x * 9.0);
    vec3 p = o + vec3(cos(t) * r, wob * (near ? 1.7 : 7.0), sin(t) * r * 0.75);
    float hd = atan(-sin(t), cos(t) * 0.75), glide = smoothstep(-0.2, 0.5, sin(t * (near ? 5.0 : 3.0) + s.x * 20.0)), f = sin(uTime * (near ? 21.0 : 8.5) + s.x * 30.0) * (0.75 - 0.6 * glide) + 0.12;
    float ax = abs(position.x); vec3 q = vec3(position.x, ax * f + max(ax - 1.0, 0.0) * f * 0.6, position.z) * s.y * 0.62; float c = cos(hd), n = sin(hd), b = -0.35; q.xy = vec2(q.x * cos(b) - q.y * sin(b), q.x * sin(b) + q.y * cos(b));
    q = vec3(q.x * c + q.z * n, q.y, q.z * c - q.x * n); vA = 1.0; vS = 0.0; vUv = vec2(0.0); vR = vec3(0.0); vU = vec3(0.0);
    gl_Position = projectionMatrix * viewMatrix * vec4(p + q, 1.0);
}`, `
void main() { gl_FragColor = vec4(vec3(0.016, 0.017, 0.022) * (uHorizon + uSunColor * 0.3), 1.0); }`, false, true);

// ---- Sparks: thrown when the hammer lands ---------------------------------------------------------------------------
const anvil = marks.find((m) => m.name === "smithy.anvil")!.at, embers: Seed[] = [];
for (let i = 0; i < 70; i++) embers.push({ at: anvil, a: hash1(i * 1.9), b: hash1(i * 2.7), c: hash1(i * 4.9) });
swarm(quad, embers, `
uniform float uStrike;
void main() {
    vec3 o, s; seeds(o, s);
    float t = uTime - uStrike, life = 0.35 + 0.55 * s.y, n = floor(uStrike * 7.0), a = 6.283 * h1(s.x * 9.0 + n), e = 0.15 + 0.9 * h1(s.z * 7.0 + n * 1.3), sp = 1.6 + 3.2 * h1(s.y * 5.0 + n * 2.1);
    vec3 v = vec3(cos(a) * cos(e), sin(e), sin(a) * cos(e)) * sp, p = o + vec3(0.0, 0.05, 0.0) + v * t - vec3(0.0, 4.9 * t * t, 0.0); p.y = max(p.y, o.y - 0.86);
    vA = t < life ? 1.0 - t / life : 0.0; vS = s.z; vUv = uv;
    vec3 go = v - vec3(0.0, 9.8 * t, 0.0); vec3 r = vec3(viewMatrix[0][0], viewMatrix[1][0], viewMatrix[2][0]), u = vec3(viewMatrix[0][1], viewMatrix[1][1], viewMatrix[2][1]);
    face(p, position.xy * vec2(0.007, 0.05 + 0.03 * s.x) * step(0.01, vA), atan(-dot(go, r), dot(go, u)));
}`, `
void main() { float a = smoothstep(1.0, 0.1, length(vUv * 2.0 - 1.0)); gl_FragColor = vec4(vec3(9.0, 3.6, 0.7) * a * vA, 1.0); }`, true);
export function strike(): void { uStrike.value = sky.uTime.value; }
export function drift(eye: Vector3): void { uEye.value.copy(eye); }

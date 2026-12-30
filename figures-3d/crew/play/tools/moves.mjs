// node tools/moves.mjs [IN.glb OUT.glb]     dist/rescuer.glb and everything he can do -> dist/rescuer-moves.glb: one file for Blender, Unity, Unreal, Godot
// rec_*: the recordings the page searches ten times a second, as they are. play_*: he walks, runs, stands, greets and speaks as the page makes him do it (hands clear of the vest, feet on the ground).
// Every movement begins at the origin, looks along +Z and carries him through the scene; 30 pictures a second. The page's own code works out wrists, shoulders and fingers.
import fs from 'node:fs'; import path from 'node:path'; import * as THREE from 'three'; import { library, Mover } from '../src/motion.js';
const play = path.join(import.meta.dirname, '..'), A = path.join(play, 'assets'), IN = process.argv[2] || path.join(play, 'dist/rescuer.glb'), OUT = process.argv[3] || path.join(play, 'dist/rescuer-moves.glb'), FPS = 30;
globalThis.fetch = async f => ({ json: async () => JSON.parse(fs.readFileSync(f, 'utf8')), arrayBuffer: async () => { const b = fs.readFileSync(f); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) } });
const info = JSON.parse(fs.readFileSync(path.join(A, 'rescuer.json'), 'utf8')), ix = Object.fromEntries(info.bones.map((n, i) => [n, i])), L = await library(n => path.join(A, n)), lib = L.lib;
const world = { ground: () => 0, normal: () => [0, 1, 0], collide: () => null };      // an endless flat floor
const person = () => { const man = { ix, rest: info.rest.map(a => new THREE.Vector3(...a)), turn: info.bones.map(() => new THREE.Quaternion()), root: new THREE.Vector3(...info.rest[0]), follow() { } }, mover = new Mover(man, L, world, { x: 0, z: 0, yaw: 0 }); mover.walker.radioAt = info.radio; return { man, mover } };
const take = (name, source, set) => ({ name, source, set, hips: [], turn: info.bones.map(() => []) }), keep = (T, man) => { T.hips.push(man.root.x, man.root.y, man.root.z); man.turn.forEach((q, i) => { const o = T.turn[i], n = o.length; let s = 1; if (n && o[n - 4] * q.x + o[n - 3] * q.y + o[n - 2] * q.z + o[n - 1] * q.w < 0) s = -1; o.push(q.x * s, q.y * s, q.z * s, q.w * s) }) };

const takes = [];
// 1. as the page makes him do it: [seconds, way he goes, more]
const go = (name, what, ...steps) => { const { man, mover } = person(), T = take(name, what, 'play'); for (let i = 0; i < 90; i++) mover.update(1 / 60, { move: [0, 0], look: [0, 0] }); let n = 0; const x0 = mover.walker.W.x, z0 = mover.walker.W.z; for (const [s, move, more] of steps) { let first = true; for (let i = 0; i < s * 60; i++) { mover.update(1 / 60, { move, look: [0, 0], ...(more?.run ? { run: true } : {}), ...(first && more?.wave ? { wave: true } : {}), ...(first && more?.radio ? { radio: true } : {}) }); first = false; if (n++ % (60 / FPS) === 0) { man.root.x -= x0; man.root.z -= z0; keep(T, man); man.root.x += x0; man.root.z += z0 } } } takes.push(T) };
const run = { run: true };
go('play_stand', 'standing', [12, [0, 0]]);
go('play_walk', 'walks a square and stops', [.6, [0, 0]], [4, [0, 1]], [4, [1, 0]], [4, [0, -1]], [4, [-1, 0]], [2.4, [0, 0]]);
go('play_run', 'runs a square and stops', [.6, [0, 0]], [3.4, [0, 1], run], [3.4, [1, 0], run], [3.4, [0, -1], run], [3.4, [-1, 0], run], [2.4, [0, 0]]);
go('play_greet', 'greets', [.4, [0, 0]], [(lib.wave.n / 60) + 1.2, [0, 0], { wave: true }]);
go('play_radio', 'speaks into the radio', [.4, [0, 0]], [8.6, [0, 0], { radio: true }]);
// 2. the recordings
const count = {}, short = c => c.set === 'idle' ? `rec_stand_${count.s = (count.s || 0) + 1}` : 'rec_' + c.name.toLowerCase().replace(/^walk_random_speed_transitions_take_/, 'walk_speeds_').replace(/^walk_jog_random_take_/, 'walk_jog_').replace(/^walk_random_take_/, 'walk_').replace(/^(s\d|u4)_(\w+?)_(\d+)$/, '$2_$1_$3');
for (const c of lib.clips) {
  const { man, mover } = person(), T = take(short(c), c.name, 'rec'), R = lib.root, o = c.start * 3, x0 = R[o], z0 = R[o + 1], y0 = R[o + 2], s = Math.sin(-y0), k = Math.cos(-y0), up = new THREE.Vector3(0, 1, 0), qy = new THREE.Quaternion(), q = new THREE.Quaternion(); let v = 0;
  for (let i = 0; i < c.len; i += 60 / FPS) {
    const id = c.start + i, r = id * 3, j = Math.min(id + 1, c.start + c.len - 1), h = j - 1, now = Math.hypot(R[j * 3] - R[h * 3], R[j * 3 + 1] - R[h * 3 + 1]) * 60, P = lib.pose(id), dx = R[r] - x0, dz = R[r + 1] - z0, yaw = R[r + 2] - y0; v += ((i ? now : now) - v) * (i ? .12 : 1);
    qy.setFromAxisAngle(up, yaw); man.root.set(P.p[0], P.p[1], P.p[2]).applyQuaternion(qy); man.root.x += k * dx + s * dz; man.root.z += -s * dx + k * dz;
    P.q.forEach((a, n) => { q.set(a[0], a[1], a[2], a[3]); if (n === 0) q.premultiply(qy); man.turn[mover.map[n]].copy(q) }); mover.twist(); const w = mover.walker; w.vel = [v, 0]; w.time = i / 60; for (let n = i ? 1 : 60; n--;) mover.fingers(1 / FPS); keep(T, man)
  }
  takes.push(T);
}

// 3. into the model
const b = fs.readFileSync(IN), jl = b.readUInt32LE(12), g = JSON.parse(b.toString('utf8', 20, 20 + jl)), bin = [b.subarray(28 + jl, 28 + jl + b.readUInt32LE(20 + jl))]; let at = bin[0].length; const node = Object.fromEntries(g.nodes.map((n, i) => [n.name, i])); g.animations = [];
const view = (arr, type, componentType, more = {}) => { while (at % 4) { bin.push(Buffer.alloc(1)); at++ } const d = Buffer.from(arr.buffer, arr.byteOffset, arr.byteLength); g.bufferViews.push({ buffer: 0, byteOffset: at, byteLength: d.length }); bin.push(d); at += d.length; g.accessors.push({ bufferView: g.bufferViews.length - 1, componentType, type, count: arr.length / { SCALAR: 1, VEC3: 3, VEC4: 4 }[type], ...more }); return g.accessors.length - 1 };
const FINGER = /^(thumb|index|middle|ring|pinky)\d[LR]$/;
/** Leaves out keys that lie on the straight line between their neighbours, to within `most` (metres, or half the angle of a turn). -> the keys that stay */
const thin = (a, d, n, most) => { const stay = [0]; let i = 0; while (i < n - 1) { let j = i + 1; next: while (j + 1 < n && j - i < 60) { const e = j + 1; for (let k = i + 1; k < e; k++) { const f = (k - i) / (e - i); let s = 0; for (let c = 0; c < d; c++) { const x = a[i * d + c] + (a[e * d + c] - a[i * d + c]) * f - a[k * d + c]; s += x * x } if (s > most * most) break next } j = e } stay.push(j); i = j } return stay };
for (const T of takes) {
  const n = T.hips.length / 3, time = at => { const f = new Float32Array(at.map(i => i / FPS)); return { at, id: view(f, 'SCALAR', 5126, { min: [f[0]], max: [f.at(-1)] }) } }; const anim = { name: T.name, channels: [], samplers: [], extras: { source: T.source } };
  const put = (bone, p, t, out) => { anim.samplers.push({ input: t.id, interpolation: 'LINEAR', output: out }); anim.channels.push({ sampler: anim.samplers.length - 1, target: { node: node[bone], path: p } }) };
  { const t = time(thin(T.hips, 3, n, T.set === 'rec' ? .001 : .0005)), a = new Float32Array(t.at.length * 3); t.at.forEach((f, k) => { for (let c = 0; c < 3; c++) a[k * 3 + c] = T.hips[f * 3 + c] }); put('hips', 'translation', t, view(a, 'VEC3', 5126)) }
  info.bones.forEach((name, i) => { const q = T.turn[i]; let far = 0; for (let k = 4; k < q.length; k += 4) far = Math.max(far, 1 - Math.abs(q[k] * q[0] + q[k + 1] * q[1] + q[k + 2] * q[2] + q[k + 3] * q[3])); if (far < 1e-8 && Math.abs(q[3]) > .9999999) return; const t = time(far < 1e-8 ? [0, n - 1] : thin(q, 4, n, (FINGER.test(name) ? .6 : T.set === 'rec' ? .3 : .12) * Math.PI / 360)), a = new Int16Array(t.at.length * 4); t.at.forEach((f, k) => { for (let c = 0; c < 4; c++) a[k * 4 + c] = Math.round(Math.min(1, Math.max(-1, q[f * 4 + c])) * 32767) }); put(name, 'rotation', t, view(a, 'VEC4', 5122, { normalized: true })) });
  g.animations.push(anim);
}
while (at % 4) { bin.push(Buffer.alloc(1)); at++ } g.buffers[0].byteLength = at;
g.asset.copyright = 'Movement: HOLD, RAI Institute and Boston Dynamics, CC BY 4.0, adapted. Greeting: Microsoft Rocketbox library, MIT. Head and body: GNM, Google, Apache 2.0, changed. The rest: own work, all rights reserved.';
let j = Buffer.from(JSON.stringify(g)); j = Buffer.concat([j, Buffer.alloc((4 - j.length % 4) % 4, 32)]); const head = Buffer.alloc(20), mid = Buffer.alloc(8); head.write('glTF', 0); head.writeUInt32LE(2, 4); head.writeUInt32LE(28 + j.length + at, 8); head.writeUInt32LE(j.length, 12); head.write('JSON', 16); mid.writeUInt32LE(at, 0); mid.write('BIN\0', 4);
fs.mkdirSync(path.dirname(OUT), { recursive: true }); fs.writeFileSync(OUT, Buffer.concat([head, j, mid, ...bin]));
for (const T of takes) { const n = T.hips.length / 3; let way = 0, low = 9, high = 0; for (let i = 0; i < n; i++) { const y = T.hips[i * 3 + 1]; low = Math.min(low, y); high = Math.max(high, y); if (i) way += Math.hypot(T.hips[i * 3] - T.hips[i * 3 - 3], T.hips[i * 3 + 2] - T.hips[i * 3 - 1]) } console.log(T.name.padEnd(22), (n / FPS).toFixed(1).padStart(6), 's', way.toFixed(1).padStart(6), 'm   hips', low.toFixed(2), 'to', high.toFixed(2), '  ', T.source) }
console.log(path.basename(OUT), takes.length, 'movements,', g.animations.reduce((s, m) => s + m.samplers.reduce((u, x) => u + g.accessors[x.input].count, 0), 0), 'keys,', (fs.statSync(OUT).size / 1e6).toFixed(1), 'MB');

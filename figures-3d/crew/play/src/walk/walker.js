// The man on his feet: input in, a pose out, 60 steps a second. No drawing in here.
// Movement matching after our own playable villager (output/swarm-results/play-a): ten times a second, and at once when the wish changes, the library (HOLD, recorded people) is searched for the
// moment that fits his feet, his hips and the path that is asked for. Starts, stops and turns are therefore people starting, stopping and turning.
import { Q, V, clamp, wrap, smooth } from './math.js'; import { ID, Body, clonePose, twoBone, ARM, LEG } from './skeleton.js'; import { Inertial, spring } from './blend.js'; import { Feet } from './feet.js';
/** The radio call, seconds after his hand has set out: they speak, he presses the button, answers, lets go, they have heard him, his hand comes down. */
export const CALL = { base: .50, key: 3.26, say: 3.44, over: 5.08, reply: 5.42, end: 6.90 };
export const DT = 1 / 60; export const PACE = { walk: 1.28, run: 2.85, steer: 2.6 };
const add = (pose, j, r) => { pose.q[j] = Q.mul(pose.q[j], Q.exp(r)) }, before = (pose, j, r) => { pose.q[j] = Q.mul(Q.exp(r), pose.q[j]) };
export class Walker {
  constructor(lib, body, world, at = { x: 0, z: 0, yaw: 0 }) {
    this.lib = lib; this.body = body; this.world = world; this.W = { x: at.x, y: 0, z: at.z, yaw: at.yaw }; this.t = lib.clips.find(c => c.set === 'idle').start + 20; this.rate = 1; this.inert = new Inertial(); this.feet = new Feet(body, world.ground, world.normal, world.sole); this.F = { G: [], P: [] }; this.FS = { G: [], P: [] };
    this.vel = [0, 0]; this.yawV = 0; this.goalYaw = at.yaw; this.played = new Float32Array(lib.n).fill(-9); this.sinceSearch = 9; this.sinceCut = 9; this.lastGoal = [0, 0, at.yaw]; this.look = 0; this.lookV = 0; this.lean = [0, 0]; this.time = 0; this.rvOff = [0, 0]; this.ryOff = 0; this.prevBase = this.base = null; this.stats = { cuts: 0 }; this.wish = 0; this.acts = { wave: { on: 0, t: 0 }, radio: { on: 0, t: 0 } }; this.hop = null; this.air = 0;
  }
  // ---- which recordings may be used now
  sets() { const v = Math.hypot(...this.vel); if (this.stillT > .5) return ['idle']; const fast = this.wish > 1.75 || v > 1.75; return fast ? ['run', 'go'] : this.wish > .1 || v > .35 ? ['go'] : ['go', 'idle'] }
  query(goalV, goalYaw) {
    const q = new Float32Array(27), base = Math.round(this.t) * 27; q.set(this.lib.F.subarray(base, base + 15)); const v0 = Math.hypot(...this.vel), lose = v0 > .3 ? Math.max(0, v0 - (goalV[0] * this.vel[0] + goalV[1] * this.vel[1]) / v0) : 0; const W = this.W, hv = .15 + .045 * lose, hy = .17 + .02 * lose, y = 4 * .6931 / hv / 2, ca = Math.cos(-W.yaw), sa = Math.sin(-W.yaw), dy = wrap(goalYaw - W.yaw);
    [20, 40, 60].forEach((f, i) => { const T = f / 60, e = Math.exp(-y * T); const p = [0, 1].map(c => { const j0 = this.vel[c] - goalV[c], j1 = j0 * y; return e * ((-j1) / (y * y) + (-j0 - j1 * T) / y) + j1 / (y * y) + j0 / y + goalV[c] * T }); const yy = 4 * .6931 / hy / 2, ey = Math.exp(-yy * T) * (1 + yy * T), a = dy * (1 - ey); q[15 + i * 2] = ca * p[0] + sa * p[1]; q[16 + i * 2] = -sa * p[0] + ca * p[1]; q[21 + i * 2] = Math.sin(a); q[22 + i * 2] = Math.cos(a) });
    return this.lib.normTraj(q);
  }
  cut(id) {
    const to = this.lib.pose(id), nx = this.lib.pose(this.lib.next(id)), from = this.base || to, prev = this.prevBase || from, d = this.lib.delta(id, 1), y = this.W.yaw, s = Math.sin(y), c = Math.cos(y), nv = [(c * d[0] + s * d[1]) * 60, (-s * d[0] + c * d[1]) * 60]; this.inert.cut(from, prev, to, nx, DT); this.inert.slow = this.stillT > .5 ? 2.6 : 1.15; this.rvOff = [this.vel[0] - nv[0], this.vel[1] - nv[1]]; this.ryOff = this.yawV - d[2] * 60; this.rvTau = .09 + .035 * Math.hypot(...this.rvOff); this.t = id; this.sinceCut = 0; this.stats.cuts++;
  }
  match(goalV, goalYaw, force) {
    const cur = Math.round(this.t), left = this.lib.left(cur); this.sinceSearch += DT; const calm = Math.hypot(...goalV) < .05 && Math.hypot(...this.vel) < .12 && Math.abs(wrap(goalYaw - this.W.yaw)) < .3; this.stillT = calm ? (this.stillT || 0) + DT : 0; if (!(force || left < 3 || this.sinceSearch > .1)) return; this.sinceSearch = 0;
    const q = this.query(goalV, goalYaw), sets = this.sets(), cs = this.lib.clips[this.lib.clipOf[cur % this.lib.n]].set, inSet = sets.includes(cs) || cs === 'run' && sets.includes('go'), moving = Math.hypot(...goalV) > .1, r = this.lib.search(q, sets, cur, moving ? this.played : null, this.time), cc = inSet && left > 2 ? this.lib.cost(cur, q) : Infinity, bias = calm ? 3.0 : this.sinceCut < .25 && !force ? 1.2 : .42; if (cc > r.cost + bias || left < 3 && cc === Infinity || left <= 1) this.cut(r.id);
  }
  // ---- one step
  step(input) {
    this.time += DT; const W = this.W, gv = [input.move[0], input.move[1]], mag = Math.min(1, Math.hypot(...gv)); let goalV = [0, 0]; this.wantsMove = mag > .1;
    if (mag > .1) { const top = input.run ? PACE.run : PACE.walk, speed = top * (mag < .95 ? Math.max(.45, mag) : 1); const now = Math.hypot(...this.vel), off = now > 1.7 ? Math.abs(wrap(Math.atan2(gv[0], gv[1]) - Math.atan2(this.vel[0], this.vel[1]))) : 0, brake = input.run ? 1 - .58 * smooth(.75, 2.1, off) : 1; /* he shortens his steps before he runs off in quite another direction */ goalV = [gv[0] / mag * speed * brake, gv[1] / mag * speed * brake]; this.goalYaw = Math.atan2(gv[0], gv[1]); if (this.world.free) goalV = this.heed(goalV) }
    else if (input.turn) { this.turnHeld = (this.turnHeld || 0) + DT; this.goalYaw = W.yaw + input.turn * (.75 + .45 * smooth(0, .4, this.turnHeld)) } else if (this.turnHeld) { this.goalYaw = W.yaw + clamp(wrap(this.goalYaw - W.yaw), -.35, .35); this.turnHeld = 0 }
    this.wish = Math.hypot(...goalV); const L = this.lastGoal, change = Math.hypot(goalV[0] - L[0], goalV[1] - L[1]) > .35 || Math.abs(wrap(this.goalYaw - L[2])) > .35; if (change) this.lastGoal = [goalV[0], goalV[1], this.goalYaw]; this.match(goalV, this.goalYaw, change);
    const f = this.lib.delta(Math.round(this.t), 30), cs = Math.hypot(f[0], f[1]) * 2, gs = this.wish, want = gs > .3 && cs > .4 ? clamp(gs / cs, .87, 1.16) : 1; this.rate += (want - this.rate) * (1 - Math.exp(-DT / .15));
    { const i = Math.round(this.t) % this.lib.n; for (let j = Math.max(0, i - 2); j <= Math.min(this.lib.n - 1, i + 2); j++) this.played[j] = this.time + .8 }
    this.advance(this.rate, goalV); this.finish(input);
  }
  /** He sees an edge coming: he turns along it when that is nearly his way, otherwise he slows down and stops in front of it. */
  heed(g) {
    const s = Math.hypot(...g), dx = g[0] / s, dz = g[1] / s, W = this.W, far = s > 2 ? 3.0 : .9, clear = a => { const c = Math.cos(a), n = Math.sin(a), x = dx * c + dz * n, z = dz * c - dx * n; let d = 0; while (d < far && this.world.free(W.x + x * (d + .1), W.z + z * (d + .1))) d += .1; return [d, x, z] }, c = clear(0)[0]; if (c >= far) return g;
    const turn = (list, need, most) => { for (const a of list) { const [d, x, z] = clear(a); if (d >= need) { const v = Math.min(s, most) * Math.cos(a); this.goalYaw = Math.atan2(x, z); return [x * v, z * v] } } }; const r = turn([.25, -.25, .5, -.5], far, 9) || c < .4 && turn([.75, -.75, 1, -1], .8, PACE.walk); if (r) return r;
    if (s > 2) return c > 2.3 ? g : c > .75 ? [dx * PACE.walk, dz * PACE.walk] : [0, 0]; return c > .4 ? g : [0, 0];
  }
  advance(rate, goalV) {
    const W = this.W, a = Math.floor(this.t), d = this.lib.delta(a, 1); let nt = this.t + rate; const last = a + this.lib.left(a); if (nt > last) nt = last; const moved = nt - this.t; this.t = nt; const s = Math.sin(W.yaw), c = Math.cos(W.yaw); let vx = (c * d[0] + s * d[1]) * 60 * moved, vz = (-s * d[0] + c * d[1]) * 60 * moved, vy = d[2] * 60 * moved;
    const e = Math.exp(-DT / (this.rvTau || .09)), e2 = Math.exp(-DT / .09); this.rvOff = this.rvOff.map(x => x * e); this.ryOff *= e2; vx += this.rvOff[0]; vz += this.rvOff[1]; vy += this.ryOff; const sp = Math.hypot(vx, vz), mv = clamp(sp / .8, 0, 1), con = this.lib.contacts(Math.round(this.t)), swing = con[0][0] + con[0][1] === 0 || con[1][0] + con[1][1] === 0 ? 1 : 0, fut = this.lib.delta(Math.round(this.t), 24)[2], err = wrap(this.goalYaw - W.yaw - fut);
    vy += clamp(err * PACE.steer, -2.2, 2.2) * (.25 + .75 * swing) * Math.max(mv, swing * .55); const gs = Math.hypot(...goalV); if (gs > .3 && sp > .3) { const da = clamp(wrap(Math.atan2(goalV[0], goalV[1]) - Math.atan2(vx, vz)), -.5, .5) * .18 * mv, cs = Math.cos(da), sn = Math.sin(da);[vx, vz] = [cs * vx + sn * vz, -sn * vx + cs * vz] }
    let nx = W.x + vx * DT, nz = W.z + vz * DT; const r = this.world.collide?.(nx, nz); if (r) { nx = r[0]; nz = r[1] } this.vel = [(nx - W.x) / DT, (nz - W.z) / DT]; W.x = nx; W.z = nz; W.yaw += vy * DT; this.yawV = vy;
  }
  // ---- everything on top of the recorded pose
  finish(input) {
    const lib = this.lib, W = this.W, body = this.body, raw = lib.sample(this.t), pose = this.inert.apply(raw, DT); this.sinceCut += DT; this.prevBase = this.base; this.base = clonePose(pose); const con = lib.contacts(Math.round(this.t)), v = Math.hypot(...this.vel);
    // eyes and head lead a turn; the head really arrives where the eyes want it (trim: what the recorded pose adds or swallows)
    const lead = clamp(wrap(this.goalYaw - W.yaw), -.85, .85), see = clamp(input.look?.[0] || 0, -1.28, 1.28), jump = see - (this.seen ?? see); this.seen = see; this.seeV = (this.seeV || 0) + ((Math.abs(jump) < .08 ? jump / DT : 0) - (this.seeV || 0)) * (1 - Math.exp(-DT / .10)); /* whoever walks round him is not followed with a delay */ const busy = this.wantsMove || input.turn, ly = (busy ? lead + (see - lead) * .7 * smooth(0, 1, this.acts.wave.on) : see + clamp(this.seeV * .27, -.35, .35)) + (this.trim ||= 0);[this.look, this.lookV] = spring(this.look, this.lookV, ly, .20, DT); add(pose, ID.chest, [0, this.look * .05, 0]); add(pose, ID.chest2, [0, this.look * .13, 0]); add(pose, ID.neck, [0, this.look * .28, 0]); add(pose, ID.head, [0, this.look * .34, 0]);      // together .80 of it (life.js TURN)
    this.nod = (this.nod || 0) + ((this.wantsMove ? 0 : clamp(input.look?.[1] || 0, -.50, .4)) - (this.nod || 0)) * (1 - Math.exp(-DT / .22)); add(pose, ID.neck, [this.nod * .4, 0, 0]); add(pose, ID.head, [this.nod * .5, 0, 0]);
    { const g = this.world.ground, dd = g(W.x + Math.sin(W.yaw) * .75, W.z + Math.cos(W.yaw) * .75) - g(W.x, W.z), w = clamp(Math.abs(dd) * 1.9, 0, .40) * clamp(v, 0, 1); this.down = (this.down || 0) + (w - (this.down || 0)) * (1 - Math.exp(-DT / .2)); if (this.down > .002) { add(pose, ID.neck, [this.down * .4, 0, 0]); add(pose, ID.head, [this.down * .6, 0, 0]) }
      const h1 = g(W.x + Math.sin(W.yaw) * .35, W.z + Math.cos(W.yaw) * .35), h0 = g(W.x - Math.sin(W.yaw) * .35, W.z - Math.cos(W.yaw) * .35), sl = clamp((h1 - h0) / .7, -.5, .5) * clamp(v, 0, 1); this.lean[0] += (sl * (sl > 0 ? .95 : .22) - this.lean[0]) * (1 - Math.exp(-DT / .25)); add(pose, ID.spine, [this.lean[0] * .6, 0, 0]); add(pose, ID.chest, [this.lean[0] * .4, 0, 0]) }
    // the body answers when it is braked or pushed into a bend
    { const a = this.acc ||= [0, 0], pv = this.lastVel || this.vel, ax = (this.vel[0] - pv[0]) / DT, az = (this.vel[1] - pv[1]) / DT; this.lastVel = [...this.vel]; const c = Math.cos(W.yaw), sn = Math.sin(W.yaw), f = clamp(sn * ax + c * az, -12, 12), l = clamp(c * ax - sn * az, -12, 12), e = 1 - Math.exp(-DT / .10); a[0] += (f - a[0]) * e; a[1] += (l - a[1]) * e; const run = smooth(1.7, 2.6, v), p = clamp(a[0] * .009, -.10, .04) + .075 * run, r = clamp(-a[1] * .010, -.10, .10) * (1 - .8 * run); add(pose, ID.spine, [p * .6, 0, r * .6]); add(pose, ID.chest, [p * .5, 0, r * .5]); add(pose, ID.neck, [-p * .5, 0, -r * .5]);
      // the shoulders stay more level than the hips: no leaning into a bend like a plank
      body.fk(pose, this.FS); const k = clamp(Q.rot(this.FS.G[ID.hips], [0, 1, 0])[0], -.4, .4); add(pose, ID.chest, [0, 0, k * .35]); add(pose, ID.neck, [0, 0, k * .25]) }
    // the eyes want the horizon to stand still: most of the recorded nodding is taken back
    body.fk(pose, this.FS); { const g = this.FS.G[ID.head], e = Math.asin(clamp(2 * (g[1] * g[2] - g[3] * g[0]), -1, 1)), c = clamp(e + this.nod * .9 + this.down + .03, -.5, .5) * .75; add(pose, ID.neck, [c * .45, 0, 0]); add(pose, ID.head, [c * .55, 0, 0]) }
    // standing, the arms hang; walking, vest and sleeves keep them a little off the body
    { const h = 1 - smooth(.15, .7, v); this.hang = (this.hang ?? h) + (h - (this.hang ?? h)) * (1 - Math.exp(-DT / .25)); pose.p = [pose.p[0], pose.p[1] + .007 * this.hang, pose.p[2]]; const o = .035 - .125 * this.hang; before(pose, ID.armL, [0, 0, o]); before(pose, ID.armR, [0, 0, -o]) }
    { const calm = this.calmArms ||= (i => ['clavL', 'clavR', 'armL', 'armR', 'foreL', 'foreR', 'handL', 'handR'].map(n => [ID[n], this.lib.pose(i).q[ID[n]].slice()]))(lib.clips.find(c => c.set === 'idle').start + 20), still = !this.wantsMove && v < .7 ? 1 : 0; this.settle = (this.settle ?? still) + (still - (this.settle ?? still)) * (1 - Math.exp(-DT / (still ? .24 : .14))); const w = .74 * smooth(0, 1, this.settle); if (w > .004) for (const [j, q] of calm) pose.q[j] = Q.slerp(pose.q[j], q, w) }
    this.clearOf(pose); this.gesture(pose, input); { body.fk(pose, this.FS); const f = Q.rot(this.FS.G[ID.head], [0, 0, 1]), miss = clamp(see * .80 - Math.atan2(f[0], f[2]), -.3, .3), calm = busy || Math.abs(see) < .02 ? 0 : 1 - smooth(.03, .14, Math.abs(ly - this.look)); this.trim = clamp(this.trim + miss * calm * DT / .22, -.34, .34); if (busy || Math.abs(see) < .02) this.trim *= 1 - DT / .5 } this.feet.tall = smooth(0, 1, this.settle); this.lands = [0, 1].map(s => this.landing(s, con)); W.y = this.feet.solve(pose, W, con, DT, this.F, this.lands); this.pose = pose; this.contacts = con;
  }
  /** Seconds until the recording puts foot s down again; null when that is not to be seen yet. */
  untilDown(s) { const lib = this.lib, t = Math.round(this.t), most = Math.min(20, lib.left(t)); for (let k = 1; k <= most; k++) { const c = lib.contacts(t + k)[s]; if (c[0] || c[1]) return k * DT / this.rate } return null }
  /** Where a foot that is in the air will come down: the next third of a second of the recording, carried on at his present speed. */
  landing(s, con) {
    if (con[s][0] || con[s][1] || !this.world.sole) return null; const t = Math.round(this.t), most = Math.min(30, this.lib.left(t) - 1); let k = 2; while (k <= most && !(c => c[0] || c[1])(this.lib.contacts(t + k)[s])) k += 2; if (k > most) return null;
    const f = this.body.fk(this.lib.pose(t + k), this.FL ||= { G: [], P: [] }), d = this.lib.delta(t, k), W = this.W, yaw = W.yaw + d[2], j = LEG[s][2], h = Q.rot(Q.mul(Q.yaw(yaw), f.G[j]), [0, 0, 1]), hy = Math.atan2(h[0], h[2]), T = k * DT / this.rate, far = this.lib.contacts(t + k)[s][0] ? -.071 : this.body.off[LEG[s][3]][2], q = Q.rot(Q.yaw(yaw), V.add(f.P[j], Q.rot(f.G[j], [0, this.body.heel[1], far])));      // it touches with heel or ball and then lies down flat round that point
    return { x: W.x + this.vel[0] * T + q[0] - Math.sin(hy) * far, z: W.z + this.vel[1] * T + q[2] - Math.cos(hy) * far, yaw: hy, k };
  }
  /** Arms and hands keep clear of hips, pockets and vest (the recorded people wore neither): what comes too near is led round outside. */
  clearOf(pose) {
    const b = this.body, f = this.FS; b.fk(pose, f); this.arm ||= [0, 1].map(() => ({ a: 0, av: 0, p: [0, 0, 0], v: [0, 0, 0] }));
    // a trunk as an upright oval in the frame of bone j: half widths, half depths, from, to, forward shift
    const oval = (p, r, j, ax, az, y0, y1, cz) => { const G = f.G[j], q = Q.rot(Q.inv(G), V.sub(p, f.P[j])), w = smooth(-.05, .02, q[1] - y0) * smooth(-.05, .02, y1 - q[1]); if (w <= 0) return null; const a = ax + r, z = az + r, u = q[0] / a, k = (q[2] - cz) / z, l = Math.hypot(u, k); if (l >= 1 || l < 1e-3) return null; const g = [u / a / l, k / z / l], n = Math.hypot(...g); return V.mul(Q.rot(G, [g[0] / n, 0, g[1] / n]), (1 - l) / n * w) };
    const rod = (p, r, A, B, R) => { const d = V.sub(B, A), t = clamp(V.dot(V.sub(p, A), d) / V.dot(d, d), 0, 1), n = V.sub(p, V.add(A, V.mul(d, t))), l = V.len(n), e = R + r - l; return e > 0 && l > 1e-3 ? V.mul([n[0] / l, n[1] / l * .3, n[2] / l], e) : null };
    const trunk = (p, r) => [oval(p, r, ID.hips, .166, .142, -.13, .17, .005), oval(p, r, ID.chest, .176, .150, -.05, .25, .018)], most = L => L.reduce((m, x) => x && (!m || V.dot(x, x) > V.dot(m, m)) ? x : m, null);
    for (let s = 0; s < 2; s++) {
      const [, A, E, H] = ARM[s], S = this.arm[s], side = s ? -1 : 1, idle = 1 - smooth(0, .25, s ? this.acts.wave.on : this.acts.radio.on);
      const e = most([...trunk(f.P[E], .066), ...trunk(V.lerp(f.P[E], f.P[H], .5), .056)]), need = e ? Math.max(0, e[0] * side) / Math.max(.15, f.P[A][1] - f.P[E][1]) : 0;[S.a, S.av] = spring(S.a, S.av, need * idle, .035, DT); if (S.a > 1e-4) { before(pose, A, [0, 0, side * S.a]); b.fk(pose, f) }
      const d = Q.rot(f.G[H], V.norm(b.off[H])), at = k => V.add(f.P[H], V.mul(d, k)), P = [[f.P[H], .038], [at(.085), .046], [at(.145), .034]], h = most(P.flatMap(([p, r]) => [...trunk(p, r), ...LEG.map(L => rod(p, r, f.P[L[0]], f.P[L[1]], .116))])) || [0, 0, 0];
      for (let i = 0; i < 3; i++)[S.p[i], S.v[i]] = spring(S.p[i], S.v[i], h[i] * idle, .035, DT); if (V.len(S.p) > 1e-3) twoBone(b, pose, f, [A, E, H], V.add(f.P[H], S.p));
    }
  }
  /** Things he does with his arms while standing or walking: greet, speak into the radio. `acts.wave.on` and `acts.radio.on` rise and fall by themselves. */
  gesture(pose, input) {
    const b = this.body, w = this.acts.wave, r = this.acts.radio, C = this.lib.wave, long = C ? (C.n - 1) / 60 : 1, free = w.on < .05 && !w.want; if (input.wave && C && free && !r.want) { w.t = 0; w.want = 1; w.keep = 1; w.rate = .96 + .07 * this.chance(); w.more = this.chance() * 2 - 1 } if (input.radio) { r.want = r.want ? 0 : 1; r.t = 0; w.stop = 1 } if (r.want) { r.t += DT; if (r.t > CALL.end) r.want = 0 }
    if (w.want) { w.t += DT * w.rate; if (w.stop) w.keep = Math.max(0, w.keep - DT / .30); if (w.t >= long || w.keep <= 0) { w.want = 0; w.stop = 0 } } else w.stop = 0; w.on = w.want ? smooth(0, .20, w.t) * (1 - smooth(long - .42, long, w.t)) * smooth(0, 1, w.keep) : 0; [r.on, r.v] = spring(r.on, r.v || 0, r.want ? 1 : 0, .19, DT); const f = this.FS;
    this.feet.sway = null; if (w.on > .001) this.greet(pose, w, C);
    if (r.on > .004 && this.radioAt) { // the left hand takes hold of the radio on his right chest, the head bends down to it
      const k = smooth(0, 1, r.on), dip = (t, d) => Math.exp(-(((r.t - t) / d) ** 2)); add(pose, ID.chest2, [.03 * k, -.10 * k, 0]); add(pose, ID.head, [(.085 * dip(2.92, .17) + .07 * dip(6.36, .16) + .03 * dip(4.66, .2)) * k, 0, 0]); /* he nods when he has understood */ const m = Math.sin(r.t * 1.1) * .35 + Math.sin(r.t * .47 + 1) * .4; add(pose, ID.neck, [(.045 + .02 * m) * k, (-.12 + .05 * m) * k, -.02 * k]); add(pose, ID.head, [(.035 + .03 * m) * k, (-.14 + .07 * m) * k, (-.035 + .02 * m) * k]); b.fk(pose, f); const C = f.G[ID.chest2], at = V.add(f.P[ID.chest2], Q.rot(C, this.radioAt.p)), hq = Q.mul(C, this.radioAt.q), wrist = V.sub(at, Q.rot(hq, this.radioAt.grip)), was = f.P[ID.handL], ease_ = k, arc = Math.sin(Math.PI * Math.min(1, k * 1.06)) * .115, go = V.add(V.lerp(was, wrist, ease_), Q.rot(C, [0, 0, arc])), wq = f.G[ID.handL]; before(pose, ID.clavL, [0, -.14 * k, .05 * k]); b.fk(pose, f); twoBone(b, pose, f, ARM[0].slice(1), go, { hint: [.55, -.6, -.1], soft: .99 }); const g = Q.slerp(wq, hq, k); pose.q[ID.handL] = Q.mul(Q.inv(f.G[ID.foreL]), g) }
  }
  chance() { this.seed = ((this.seed || 11) * 16807) % 2147483647; return this.seed / 2147483647 }
  /** The greeting of a recorded man (crew/motion/wave.py). The right arm is his altogether; trunk, head, hips and the other arm take over what he adds to the way he stood before, as far as our man stands still. */
  greet(pose, w, C) {
    const i = Math.min(C.n - 1.001, w.t * 60), k = Math.floor(i), f = i - k, at = j => Q.slerp(C.q[k][j], C.q[k + 1][j], f), N = this.waveAt ||= Object.fromEntries(C.joints.map((n, j) => [n, j])), still = 1 - smooth(.15, .9, Math.hypot(...this.vel)), one = [0, 0, 0, 1];
    const adds = (n, much) => { const j = N[n], d = Q.mul(at(j), Q.inv(C.q[0][j])); pose.q[ID[n]] = Q.mul(Q.slerp(one, d, much * w.on), pose.q[ID[n]]) }; for (const n of ['spine', 'chest', 'chest2']) adds(n, .4 + 1.0 * still); for (const n of ['neck', 'head']) adds(n, .8); for (const n of ['clavL', 'armL', 'foreL']) adds(n, 1.25 * still); add(pose, ID.head, [.075 * Math.exp(-(((w.t - .24) / .13) ** 2)), 0, 0]); /* a nod as he begins */ { const was = pose.q[ID.hips]; adds('hips', still); const back = Q.mul(Q.inv(pose.q[ID.hips]), was); for (const j of [ID.thighL, ID.thighR]) pose.q[j] = Q.mul(back, pose.q[j]) } /* the pelvis turns, the legs stay where they stand */ const h = C.hip[k], g = C.hip[k + 1], m = .92 * still * w.on, lean = h.map((x, c) => (x + (g[c] - x) * f) * m); pose.p = V.add(pose.p, lean); { const n = Math.sin(this.W.yaw), c = Math.cos(this.W.yaw); this.feet.sway = [c * lean[0] + n * lean[2], c * lean[2] - n * lean[0]] }
    for (const n of ['clavR', 'armR', 'foreR', 'handR']) pose.q[ID[n]] = Q.slerp(pose.q[ID[n]], at(N[n]), w.on);
    // held out towards whoever he greets, and never twice quite the same height
    const T = (C.n - 1) / 60, up = smooth(.35, .75, w.t) * (1 - smooth(T - .85, T - .40, w.t)) * w.on, side = clamp((this.look * .80 - this.look * .18) * .6, -.30, .50); before(pose, ID.armR, [0, side * up, .05 * w.more * up]);
  }
}
export { Body };

// Separate pieces the game moves: well gear, inn sign, bell, rowing boat, cart, bellows arm.
import { Group, Object3D } from "three";
import * as s from "clay/modeling";
import { disc, hex, Model, Shape, shapeOf, Tint, vary } from "./lib/kit";
import { darkOak, greyOak, iron, oak, paleOak } from "./lib/house";
import { linen, sack } from "./lib/props";
import { log } from "./lib/build";
import straps from "./lib/harness.json";
import { smooth } from "../src/world/noise";

const root = new Group();
function done(m: Model, name: string): void {
    const g = m.finish(name, { radius: 0.8, samples: 32, ground: false });
    g.name = name;
    root.add(g);
}
function once(turns: number, make: () => s.Part): Shape {
    const out: Shape[] = [];
    s.detail(turns, () => { out.push(shapeOf(make())); });
    return out[0];
}

/** A curved skin given as a point for each (u, v), in our own Y-up frame. */
function skin(name: string, at: (u: number, v: number) => [number, number, number], slices: number, stacks: number): Shape {
    return shapeOf(s.surface(name, (u, v, out) => { const q = at(u, v); out.set(q[0], -q[2], q[1]); }, slices, stacks));
}

export default function bake(): Object3D {
    let m = new Model(141);
    // A drum turned from one log, hooped at its ends, with the hemp wound on in one and a half layers.
    log(m, [-0.94, 0, 0, 0.94, 0, 0], 0.2, hex(0x8a7a66), { sides: 12, knobby: 0.3 });
    for (const x of [-0.9, 0.9]) m.aim("metal", disc[0], x, 0, 0, 1, 0, 0, 0, 1, 0, 0.212, 0.03, 0.212, iron);
    m.pole("metal", -1.0, 0, 0, -0.92, 0, 0, 0.05, iron);
    for (let i = 0; i < 27; i++) m.aim("cloth", disc[0], -0.3 + i * 0.022, m.rng.spread(0.002), m.rng.spread(0.002), 1, m.rng.spread(0.05), m.rng.spread(0.05), 0, 1, 0, 0.243, 0.0205, 0.243, vary(hex(0x9b8357), m.rng, 0.16));
    for (let i = 0; i < 11; i++) m.aim("cloth", disc[0], -0.19 + i * 0.022, 0, 0, 1, m.rng.spread(0.06), m.rng.spread(0.06), 0, 1, 0, 0.282, 0.0205, 0.282, vary(hex(0x9b8357), m.rng, 0.16));
    m.beam("metal", 1.115, -0.02, 0, 1.115, 0.30, 0, 0.042, 0.03, iron);
    m.pole("timber", 1.12, 0.28, 0, 1.42, 0.28, 0, 0.034, paleOak);
    m.pole("metal", 0.9, 0, 0, 1.14, 0, 0, 0.05, iron);
    done(m, "windlass");

    m = new Model(142);
    m.place("board", once(14, () => s.shell(s.cone("pail", 0.8, 1, 1), 0.06, "top")), 0, 0, 0, 0.32, 0.3, 0.32, greyOak);
    for (const y of [0.05, 0.22]) m.place("metal", disc[0], 0, y, 0, 0.29 + y * 0.12, 0.025, 0.29 + y * 0.12, iron);
    for (let i = 0; i < 7; i++) {
        const a = (i / 7) * Math.PI, b = ((i + 1) / 7) * Math.PI;
        m.pole("metal", Math.cos(a) * 0.15, 0.3 + Math.sin(a) * 0.17, 0, Math.cos(b) * 0.15, 0.3 + Math.sin(b) * 0.17, 0, 0.014, iron);
    }
    m.place("metal", disc[0], 0, 0.22, 0, 0.27, 0.02, 0.27, { r: 0.05, g: 0.07, b: 0.07 });
    done(m, "bucket");

    m = new Model(143);
    for (const x of [-0.3, 0.3]) m.pole("metal", x, 0, 0, x, -0.12, 0, 0.015, iron);
    m.block("board", 0, -0.5, 0, 0.9, 0.76, 0.05, hex(0x2f4a48), 0, 0, true);
    for (const y of [-0.13, -0.87]) m.beam("timber", -0.47, y, 0, 0.47, y, 0, 0.05, 0.075, darkOak);
    for (const x of [-0.46, 0.46]) m.beam("timber", x, -0.13, 0, x, -0.87, 0, 0.05, 0.075, darkOak);
    // A gilt fish over two waves, on both sides.
    const gold = hex(0xd0a13e);
    for (const z of [-0.035, 0.035]) {
        m.aim("clay", disc[0], 0.02, -0.42, z * 0.9, 0, 0, z, 0, 1, 0, 0.44, 0.012, 0.17, gold);
        m.block("clay", -0.27, -0.42, z, 0.13, 0.15, 0.014, gold, 0, 0.78, true);
        for (let k = 0; k < 2; k++) for (let i = 0; i < 8; i++) m.beam("clay", -0.32 + i * 0.08, -0.64 - k * 0.1 + (i % 2) * 0.03, z, -0.24 + i * 0.08, -0.64 - k * 0.1 + ((i + 1) % 2) * 0.03, z, 0.022, 0.014, hex(0xcdbd98));
    }
    done(m, "sign");

    m = new Model(144);
    m.place("metal", once(22, () => s.shell(s.loft("bell", [s.station(0, 1, 1), s.station(0.12, 0.86, 0.86), s.station(0.5, 0.62, 0.62), s.station(0.85, 0.52, 0.52), s.station(1, 0.3, 0.3)]), 0.05, "start")), 0, -0.95, 0, 0.86, 0.82, 0.86, hex(0x8a6a3a));
    m.beam("timber", -0.62, 0, 0, 0.62, 0, 0, 0.2, 0.22, oak);
    for (const x of [-0.14, 0.14]) m.beam("metal", x, -0.16, 0, x, 0.1, 0, 0.05, 0.05, iron);
    m.pole("metal", 0, -0.2, 0, 0, -0.98, 0, 0.05, iron);
    m.place("metal", disc[0], 0, -1.02, 0, 0.16, 0.12, 0.16, iron);
    done(m, "bell");

    // Clinker rowing boat, bow toward +X: six bent planks a side, each lapping over the one below, on a keel that runs up into the stem.
    m = new Model(145);
    {
        const beamAt = (u: number): number => u < 0.45 ? 0.62 - 0.17 * Math.pow((0.45 - u) / 0.45, 2) : 0.62 * (1 - Math.pow((u - 0.45) / 0.55, 2.4));
        const sheer = (u: number): number => 0.47 + 0.15 * Math.pow(Math.max(0, (u - 0.35) / 0.65), 2) + 0.05 * Math.pow(Math.max(0, (0.35 - u) / 0.35), 2);
        const keel = (u: number): number => 0.02 + 0.05 * Math.pow(Math.max(0, (0.25 - u) / 0.25), 2) + 0.08 * Math.pow(Math.max(0, (u - 0.75) / 0.25), 2);
        /** A point of the hull: u from stern to bow, v from the keel to the rail, on the side e, `off` outside the inner face. */
        const hull = (u: number, v: number, e: number, off: number): [number, number, number] => {
            const fine = smooth(0.5, 1, u), q = 0.74 + 0.42 * fine, p = 1.15 - 0.2 * fine, k = keel(u), h = sheer(u) - k, w = beamAt(u);
            const y = (z: number): number => k + h * Math.pow(1 - Math.cos(z * Math.PI / 2), p), z = (n: number): number => w * Math.pow(Math.sin(n * Math.PI / 2), q);
            const v0 = Math.max(0, v - 0.02), v1 = v0 + 0.04, ty = y(v1) - y(v0), tz = z(v1) - z(v0), l = 1 / Math.hypot(ty, tz);
            return [-1.75 + 3.5 * u - 0.34 * Math.pow(Math.max(0, 1 - v), 1.6) * smooth(0.55, 1, u) + 0.1 * Math.max(0, 1 - v) * smooth(0.25, 0, u), y(v) - tz * l * off, (z(v) + ty * l * off + 0.012 * fine) * e];
        };
        /** A strip whose outline `ring` is carried along the boat. Its grain runs with it. */
        const strip = (name: string, look: string, ring: number, along: number, at: (i: number, t: number) => [number, number, number], turn: boolean, t: Tint): void => {
            m.aim(look, skin(name, (u, v) => { const i = Math.round(u * ring), q = at(turn ? ring - i : i, v); return [q[2], q[0], q[1]]; }, ring, along), 0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 1, t);
        };
        const th = 0.021, n = 6, tar = hex(0x73604a), paint = hex(0x5b7478);
        for (let k = 0; k < n; k++) for (const e of [-1, 1]) {
            const lo = Math.max(0, k / n - 0.028), hi = (k + 1) / n, g = 0.04;
            const ring: [number, number][] = [[lo, 2 * th], [lo + (hi - lo) * g, 2 * th], [lo + (hi - lo) * 0.34, 1.7 * th], [lo + (hi - lo) * 0.67, 1.35 * th], [hi - (hi - lo) * g, th], [hi, th], [hi, 0], [hi - (hi - lo) * g, 0], [lo + (hi - lo) * 0.5, 0.4 * th], [lo + (hi - lo) * g, th], [lo, th], [lo, 1.96 * th], [lo, 2 * th]];
            strip("strake" + k + e, "board", 12, 34, (i, u) => hull(u, ring[i][0], e, ring[i][1]), e > 0, vary(k === n - 1 ? paint : tar, m.rng, 0.26));
        }
        // Rails along the top, outside and inside the last plank.
        const bar = (w: number, h: number): [number, number][] => [[0, 0], [w * 0.12, h * 0.1], [w, 0], [w, h * 0.88], [w * 0.88, h], [w * 0.12, h], [0, h * 0.88], [0, 0]];
        for (const e of [-1, 1]) { const r = bar(0.046, 0.05); strip("rail" + e, "timber", 7, 36, (i, u) => { const q = hull(u, 1, e, th); return [q[0] + 0.02 * smooth(0.96, 1, u), q[1] - 0.03 + r[i][1], q[2] + (r[i][0] - 0.02) * e]; }, e > 0, oak); }
        // Keel and stem, one bent timber.
        const spine = (t: number): [number, number] => { const q = t < 0.72 ? hull(t / 0.72, 0, 1, 0) : hull(1, (t - 0.72) / 0.28 * 1.06, 1, 0); return [q[0], q[1]]; };
        const box: [number, number][] = [[-0.024, 0.012], [0.024, 0.012], [0.024, -0.05], [0.016, -0.058], [-0.016, -0.058], [-0.024, -0.05], [-0.024, 0.012]];
        strip("spine", "timber", 6, 60, (i, t) => { const a = spine(Math.max(0, t - 0.01)), b = spine(Math.min(1, t + 0.01)), l = 1 / Math.hypot(b[0] - a[0], b[1] - a[1]), c = spine(t), nx = -(b[1] - a[1]) * l, ny = (b[0] - a[0]) * l; return [c[0] + nx * box[i][1], c[1] + ny * box[i][1], box[i][0]]; }, false, oak);
        // The flat stern, of three boards.
        for (let k = 0; k < 3; k++) m.aim("board", skin("stern" + k, (u, v) => { const i = Math.round(u * 5), y = (k + [0.012, 0.988, 0.988, 0.012, 0.012, 0.012][i]) / 3, face = [0, 0, 1, 1, 0.02, 0][i], q = hull(0, y, 1, th); return [-q[1], (v * 2 - 1) * q[2], -(q[0] + 0.004 + 0.03 * face)]; }, 5, 12), 0, 0, 0, 0, 0, 1, -1, 0, 0, 1, 1, 1, vary(tar, m.rng, 0.12));
        // Ribs bent into her, and seats that end on them.
        for (const u of [0.12, 0.25, 0.38, 0.51, 0.64, 0.77, 0.88]) { const r = 0.013; m.place("timber", skin("rib" + u, (c, v) => { const a = c * Math.PI * 2, w = v * 2 - 1, e = w < 0 ? -1 : 1, q = hull(u, Math.min(1, Math.abs(w) * 0.985 + 0.002), e, -r + 0.002 + Math.cos(a) * r * 0.9); return [q[0] + Math.sin(a) * r * 1.25, q[1], q[2]]; }, 7, 40), 0, 0, 0, 1, 1, 1, vary(oak, m.rng, 0.15)); }
        const inside = (x: number, y: number): number => { const u = (x + 1.75) / 3.5; let v = 1; while (v > 0.05 && hull(u, v, 1, 0)[1] > y) v -= 0.01; return hull(u, v, 1, 0)[2]; };
        for (const x of [-1.12, -0.05, 0.9]) { const w = inside(x, 0.31) - 0.012; m.beam("board", x, 0.32, -w, x, 0.32, w, 0.24, 0.03, greyOak, 0, 0, 1); }
        for (const z of [-0.17, 0, 0.17]) m.beam("board", -1.3, 0.085, z, 0.95, 0.085, z, 0.155, 0.02, greyOak, 0, 0, 1);
        // Thole pins for the oars, and the oars shipped along the seats.
        for (const e of [-1, 1]) {
            for (const x of [0.33, 0.45]) { const q = hull((x + 1.75) / 3.5, 1, e, th * 0.5); m.pole("timber", x, q[1] - 0.03, q[2], x, q[1] + 0.085, q[2], 0.024, paleOak); }
            m.pole("timber", -1.42, 0.352, e * 0.19, 0.55, 0.352, e * 0.24, 0.042, paleOak);
            m.pole("timber", 0.5, 0.352, e * 0.239, 0.80, 0.352, e * 0.246, 0.034, paleOak);
            m.block("board", 1.02, 0.352, e * 0.25, 0.52, 0.018, 0.13, paleOak, -e * 0.025, 0, true);
        }
        // A coil of line in the bow.
        const hemp = hex(0x9b8357);
        for (let i = 0; i < 64; i++) { const a = i * 0.36, b = (i + 1.06) * 0.36, r = 0.10 + 0.0011 * i, h = 0.115 + 0.022 * Math.floor(i / 18) + 0.004 * Math.sin(i * 1.7); m.pole("cloth", 1.12 + Math.cos(a) * r, h, Math.sin(a) * r, 1.12 + Math.cos(b) * (r + 0.001), h, Math.sin(b) * (r + 0.001), 0.02, hemp); }
    }
    done(m, "boat");

    // Two-wheeled cart, shafts toward +Z, axle at the origin's height.
    m = new Model(146);
    for (let k = 0; k < 6; k++) m.beam("board", -0.62 + k * 0.248, 0.12, -1.25, -0.62 + k * 0.248, 0.12, 1.15, 0.24, 0.05, greyOak, 0, 0, 1);
    for (const e of [-1, 1]) {
        m.beam("timber", e * 0.56, 0.02, -1.35, e * 0.52, 0.02, 1.2, 0.12, 0.13, oak, 1, 0);
        m.beam("timber", e * 0.52, 0.02, 1.15, e * 0.42, 0.18, 3.35, 0.085, 0.085, oak, 1, 0);
        for (let i = 0; i < 6; i++) m.beam("timber", e * 0.74, 0.12, -1.15 + i * 0.44, e * 0.84, 0.62, -1.15 + i * 0.44, 0.05, 0.05, oak, 1, 0);
        for (const y of [0.32, 0.6]) m.beam("board", e * (0.76 + y * 0.12), y, -1.25, e * (0.76 + y * 0.12), y, 1.15, 0.13, 0.035, paleOak, 1, 0);
    }
    m.beam("board", -0.72, 0.4, 1.14, 0.72, 0.4, 1.14, 0.46, 0.04, paleOak);
    m.pole("timber", -0.98, -0.06, 0, 0.98, -0.06, 0, 0.12, darkOak);
    for (let i = 0; i < 9; i++) sack(m, -0.42 + (i % 3) * 0.42, 0.14 + (i > 5 ? 0.42 : 0), -0.85 + Math.floor((i % 6) / 3) * 0.62 + (i > 5 ? 0.3 : 0), 0.5, 0.66);
    done(m, "cart");

    m = new Model(147);
    for (let i = 0; i < 18; i++) {
        const a = (i / 18) * Math.PI * 2, b = ((i + 1.06) / 18) * Math.PI * 2, R = 0.6;
        m.beam("timber", 0, Math.cos(a) * R, Math.sin(a) * R, 0, Math.cos(b) * R, Math.sin(b) * R, 0.1, 0.085, oak, 1, 0);
        m.beam("metal", 0, Math.cos(a) * (R + 0.055), Math.sin(a) * (R + 0.055), 0, Math.cos(b) * (R + 0.055), Math.sin(b) * (R + 0.055), 0.022, 0.075, iron, 1, 0);
        if (i % 2 === 0) m.beam("timber", 0, 0, 0, 0, Math.cos(a) * R, Math.sin(a) * R, 0.055, 0.05, paleOak, 1, 0);
    }
    m.aim("timber", disc[0], -0.13, 0, 0, 1, 0, 0, 0, 1, 0, 0.2, 0.26, 0.2, oak);
    done(m, "cartwheel");
    // The great bellows of the smithy. Every piece is hinged at its origin, by the nozzle, and lies along +X; the lever turns about its own middle.
    m = new Model(151);
    m.beam("board", 0.0, 0, 0, 1.12, 0, 0, 0.62, 0.045, oak, 0, 0, 1);
    m.beam("board", 0.05, 0.03, -0.2, 0.05, 0.03, 0.2, 0.09, 0.03, darkOak, 0, 0, 1);
    for (const x of [0.35, 0.8]) m.beam("timber", x, 0.045, -0.29, x, 0.045, 0.29, 0.06, 0.04, darkOak, 0, 0, 1);
    m.pole("metal", 1.06, 0.02, 0, 1.06, 0.12, 0, 0.03, iron);
    done(m, "bellowsBoard");
    m = new Model(152);
    for (const e of [-1, 1]) m.beam("cloth", 0.08, 0, e * 0.285, 1.08, 0, e * 0.325, 0.05, 0.07, hex(0x4a2f1f), 0, e);
    m.beam("cloth", 1.09, 0, -0.32, 1.09, 0, 0.32, 0.05, 0.07, hex(0x4a2f1f), 1, 0);
    done(m, "rib");
    // The lever turns about its pin: the short end (-X) lifts the bellows, the long end hangs over the smith's right hand.
    m = new Model(153);
    m.pole("timber", -0.60, 0, 0, 0.52, 0.02, 0, 0.07, oak);
    m.pole("timber", 0.50, 0.02, 0, 1.56, 0.0, 0, 0.058, oak);
    m.pole("metal", 0, 0, -0.09, 0, 0, 0.09, 0.03, iron);
    for (const x of [-0.56, 0.51, 1.5]) for (let i = 0; i < 5; i++) m.aim("thatch", disc[0], x + i * 0.012, 0.012, 0, 1, 0, 0, 0, 1, 0, 0.082, 0.012, 0.082, hex(0x8a744c));
    done(m, "lever");

    // The cart horse's straps, laid round its body by dev/harness.py. Each hangs from the bone named there.
    const strap = (name: string, loop: { normal: number[]; points: number[][] }, wide: number, thick: number, seed: number, t: Tint): void => {
        m = new Model(seed);
        const p = loop.points, n = p.length, c = [0, 1, 2].map((k) => p.reduce((q, v) => q + v[k], 0) / n);
        for (let i = 0; i < n; i++) {
            const a = p[i], b = p[(i + 1) % n], ox = (a[0] + b[0]) / 2 - c[0], oy = (a[1] + b[1]) / 2 - c[1], oz = (a[2] + b[2]) / 2 - c[2], over = 0.12;
            m.beam("clay", a[0] - (b[0] - a[0]) * over, a[1] - (b[1] - a[1]) * over, a[2] - (b[2] - a[2]) * over, b[0] + (b[0] - a[0]) * over, b[1] + (b[1] - a[1]) * over, b[2] + (b[2] - a[2]) * over, wide, thick, t, ox, oz, oy);
        }
        done(m, name);
    };
    const hide = hex(0x4a2c1a), hemp = hex(0x9a8358);
    strap("girth", straps.girth, 0.075, 0.009, 161, hide);
    strap("backstrap", straps.pad, 0.06, 0.009, 162, hide);
    strap("noseband", straps.noseband, 0.022, 0.012, 163, hemp);
    strap("headstall", straps.headstall, 0.022, 0.012, 164, hemp);
    return root;
}

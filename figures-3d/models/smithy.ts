// The smithy: open to the front (+Z), rubble at the back, with a raised hearth under a stone hood and everything a smith needs.
import { Object3D } from "three";
import * as s from "clay/modeling";
import { smooth } from "../src/world/noise";
import { disc, hex, Model, shapeOf, Tint } from "./lib/kit";
import { Anchor, barrel, lantern, marker } from "./lib/house";
import { ashlar, beam, board, crook, cut, hewn, log, pegs, plate, quoins, rubble, shaded, times } from "./lib/build";
import { Pitched, pitchedTop, shingleRoof } from "./lib/roof";
import { iron, stack, staves } from "./lib/walls";

export default function bake(): Object3D {
    const m = new Model(71), list: Anchor[] = [];
    const W = 7.6, D = 6.0, H = 2.75, stone = hex(0xa3998a), oak = hex(0x75644f), plank = hex(0x8c7d69), hx = -1.7, hz = -1.85, thick = 0.46;
    // The hearth stands against the left wall and opens towards the middle, as in the film the smith's work was read from: from the fire he turns a quarter
    // to the left and is at the anvil, facing the open side. Its parts are laid out as if it stood at the back (hx, hz) and then turned as a whole.
    const fx = -2.64, fz = 0.15, low = 0.26, hearthward = (f: () => void): void => m.within(fx - hz, fz + hx, Math.PI / 2, f);
    const rgb = (r: number, g: number, b: number): Tint => ({ r, g, b });
    /** Soot thickens round the hearth and under the roof. */
    const sooty = (x: number, y: number, z: number): Tint => {
        const k = 0.78 * smooth(2.7, 0.4, Math.hypot(x - fx, (y - 2.2) * 0.7, z - fz)) + 0.3 * smooth(1.6, 2.9, y);
        return rgb(1 - Math.min(0.86, k), 1 - Math.min(0.87, k * 1.02), 1 - Math.min(0.88, k * 1.04));
    };
    const roof: Pitched = { x0: -W / 2 - 0.4, x1: W / 2 + 0.4, front: D / 2 + 0.52, back: -D / 2 - 0.52, eaveFront: H - 0.12, eaveBack: H - 0.12, ridge: H + 3.35, ridgeZ: 0, sag: 0.17, seed: 7.7 };
    // Walls: back, and most of both sides; faces outside and in.
    const wall = (x: number, z: number, turn: number, a: number, b: number): void => {
        const c = Math.cos(turn), n = Math.sin(turn);
        m.frame(x, 0, z, turn);
        rubble(m, a, b, -0.6, H, 0, stone, { foot: 0 });
        m.frame(x - thick * n, 0, z - thick * c, turn + Math.PI);
        rubble(m, -b, -a, 0, H, 0, times(stone, 0.92), { relief: 0.9, shade: (u, y) => sooty(x - thick * n - u * c, y, z - thick * c + u * n), ends: 0.2 });
    };
    wall(0, -D / 2, Math.PI, -W / 2, W / 2);
    wall(-W / 2, 0, -Math.PI / 2, -D / 2, 1.28);
    wall(W / 2, 0, Math.PI / 2, -0.3, D / 2);
    m.frame(0, 0, 0, 0);
    quoins(m, W, D, -0.5, H, stone, undefined, [2, 3]);
    // Cut stones close the ends of the side walls.
    for (const q of [[-W / 2, 1.28], [W / 2, 0.3]]) {
        cut(m, thick, H + 0.3, 0.3, 0.003, times(stone, 1.12), "flr", true, (a, b, c, out) => out.set(q[0] - Math.sign(q[0]) * (thick / 2 - 0.005) + a, H / 2 - 0.15 + b, q[1] - 0.13 + c));
        let y = -0.3, k = 0;
        while (y < H - 0.05) {
            const h = Math.min(H - y, m.rng.range(0.24, 0.34)), long = k % 2 === 0 ? 0.5 : 0.3;
            ashlar(m, q[0] - Math.sign(q[0]) * (thick / 2 - 0.005), y + h / 2, q[1] - long / 2 + 0.03, thick + 0.03, h - 0.012, long, stone, "flrt", { round: 0.03 });
            y += h;
            k++;
        }
    }
    // Posts, braces and plates along the open side.
    const zf = D / 2 - 0.16, posts = [-W / 2 + 0.16, 0.35, W / 2 - 0.16];
    for (const x of posts) {
        beam(m, x, 0.1, zf, x, H, zf, 0.25, 0.25, oak, 0, 1, 0, { ends: "" });
        ashlar(m, x, 0.03, zf, 0.46, 0.22, 0.44, stone, "fklrt", { round: 0.05, plain: true });
        pegs(m, x, H + 0.08, zf + 0.13, 0, 0.04, oak);
        for (const e of [-1, 1]) if (Math.abs(x + e * 0.8) < W / 2) crook(m, x + e * 0.08, H - 0.78, x + e * 0.78, H - 0.02, zf, e * -0.09, 0.16, 0.15, oak, { ends: "" });
    }
    for (const x of [-W / 2 + 0.16, W / 2 - 0.16]) beam(m, x, 0.1, 1.55, x, H, 1.55, 0.2, 0.2, oak, 0, 1, 0, { ends: "" });
    beam(m, -W / 2 - 0.3, H + 0.1, zf, W / 2 + 0.3, H + 0.1, zf, 0.25, 0.26, oak);
    beam(m, -W / 2 - 0.3, H + 0.1, -D / 2 + 0.2, W / 2 + 0.3, H + 0.1, -D / 2 + 0.2, 0.25, 0.26, oak);
    for (const x of [-W / 2 + 0.16, 0.35, W / 2 - 0.16]) {
        beam(m, x, H + 0.13, -D / 2, x, H + 0.13, D / 2 + 0.1, 0.24, 0.26, times(oak, x < 1 ? 0.6 : 0.85), 1, 0);
        for (const e of [-1, 1]) beam(m, x, H + 0.2, e * 2.7, x, H + 3.0, e * 0.12, 0.16, 0.18, times(oak, 0.5), 1, 0, 0, { ends: "" });
        beam(m, x, H + 1.5, -1.45, x, H + 1.5, 1.45, 0.16, 0.18, times(oak, 0.5), 1, 0, 0, { ends: "" });
    }
    shingleRoof(m, roof, hex(0x766656), { wide: 0.16, show: 0.21, moss: 0.4, barge: hex(0x5f5141), soot: (x, z) => smooth(1.5, 0.3, Math.hypot(x - fx + 0.3, z - fz)) });
    // Boarded gables with a gap at the top where the fumes go.
    for (const e of [1, -1]) {
        m.frame(e * W / 2, 0, 0, (e * Math.PI) / 2);
        staves(m, -D / 2 + 0.05, D / 2 - 0.05, H + 0.2, H + 2.85, 0.02, plank, [], (x) => pitchedTop(roof, e * W / 2, -e * x) - 0.1, 0.23);
        beam(m, -D / 2, H + 0.12, 0.05, D / 2, H + 0.12, 0.05, 0.22, 0.18, oak);
    }
    m.frame(0, 0, 0, 0);

    // Floor of trodden earth and cinders, flagged where the work is.
    const pos: number[] = [], uv: number[] = [], col: Tint[] = [], n = 16;
    for (let i = 0; i <= n; i++) for (let k = 0; k <= n; k++) {
        const x = -W / 2 + 0.1 + ((W - 0.2) * k) / n, z = D / 2 + 0.25 - ((D + 0.05) * i) / n, q = 0.55 + 0.45 * smooth(0.6, 3.4, Math.hypot(x - fx, z - fz));
        pos.push(x, 0.058 - 0.05 * smooth(D / 2 - 0.3, D / 2 + 0.25, z), z);
        uv.push(950 + x, 30 + z);
        col.push(rgb(0.16 * q, 0.118 * q, 0.08 * q));
    }
    plate(m, "daub", n + 1, n + 1, pos, uv, col, false, 0.03);
    const r = m.rng;
    for (let i = 0; i < 7; i++) for (let k = 0; k < 5; k++) {
        const x = -2.35 + i * 0.66 + r.spread(0.05), z = -0.85 + k * 0.66 + r.spread(0.05), w = r.range(0.52, 0.64), d = r.range(0.52, 0.64);
        if (x < -1.75 || Math.hypot(x + 0.6, (z - 0.6) * 1.1) > 1.9 + r.spread(0.3)) continue;
        cut(m, w, 0.12, d, 0.03, times(hex(0x8c8274), r.range(0.7, 1)), "tflrk", true, (a, b, c, out) => out.set(x + a, 0.012 + b, z + c));
    }
    // Hearth: a low rubble bench with a kerb of cut stone, a bed of coals, and a hood on two cheeks.
    const black = rgb(0.03, 0.027, 0.024);
    hearthward(() => {
        for (const q of [[0, 0.75, 0, 1.9], [1, 0.95, Math.PI / 2, 1.5], [-1, 0.95, -Math.PI / 2, 1.5]]) {
            m.frame(hx + (q[2] === 0 ? 0 : q[0] * q[1]), 0, hz + (q[2] === 0 ? q[1] : 0), q[2]);
            rubble(m, -q[3] / 2, q[3] / 2, 0.02, 0.86 - low, 0, stone, { shade: (_u, y) => { const k = 1 - 0.55 * smooth(0.1, 0.6, y); return rgb(k, k * 0.98, k * 0.96); }, ends: 0.04 });
        }
        m.frame(hx, 0, hz, 0);
        quoins(m, 1.9, 1.5, 0.02, 0.86 - low, times(stone, 0.7), undefined, [0, 1]);
        ashlar(m, 0, 0.8 - low, 0, 1.6, 0.1, 1.2, black, "t", { plain: true });
        for (let i = 0; i < 5; i++) ashlar(m, -0.76 + i * 0.38, 0.94 - low, 0.66, 0.375, 0.18, 0.24, times(stone, r.range(0.4, 0.6)), "fkt" + (i === 0 ? "l" : i === 4 ? "r" : ""), { round: 0.035 });
        for (const e of [-1, 1]) for (let i = 0; i < 4; i++) ashlar(m, e * 0.84, 0.94 - low, 0.4 - i * 0.33, 0.24, 0.18, 0.325, times(stone, r.range(0.35, 0.5)), "lrt", { round: 0.035 });
        m.frame(0, 0, 0, 0);
        for (let i = 0; i < 230; i++) {
            const a = r.next() * 6.283, q = Math.sqrt(r.next()), hot = q < 0.6 && r.chance(0.74), z = r.range(0.05, 0.12), fierce = Math.pow(r.next(), 1.6) * (1 - q);
            m.block(hot ? "glow" : "rubble", hx + Math.cos(a) * q * 0.72, 0.86 - low + (1 - q) * 0.20 + r.next() * 0.03, hz + Math.sin(a) * q * 0.55, z, z * 0.8, z, hot ? rgb(0.35 + 0.65 * fierce, 0.055 + 0.36 * fierce, 0.008 + 0.05 * fierce) : rgb(0.02, 0.018, 0.016), r.next() * 3, r.spread(0.5));
        }
        for (const e of [-1, 1]) for (let k = 0; k < 5; k++) ashlar(m, hx + e * 0.88, 0.895 + k * 0.23, hz - 0.45, 0.26, 0.226, 0.56 - 0.05 * (k % 2), times(stone, 0.42 - 0.04 * k), "flr", { round: 0.03 });
        // The hood narrows upward from a great stone lintel.
        const y0 = 1.86, y1 = 3.5, lean = (y: number): number => Math.pow(Math.max(0, (y - y0) / (y1 - y0)), 0.85), wide = (y: number): number => 1.06 - 0.56 * lean(y), front = (y: number): number => hz + 0.62 - 0.74 * lean(y), back = -D / 2 + thick, courses = 7, tall = (y1 - y0) / courses;
        for (let k = 0; k < courses; k++) {
            const y = y0 + (k + 0.5) * tall, count = k === 0 ? 1 : k % 2 === 0 ? 3 : 4 - (k > 4 ? 1 : 0), soot = 0.62 + 0.05 * k;
            for (let i = 0; i < count; i++) {
                const a = -1 + (2 * i) / count, b = -1 + (2 * (i + 1)) / count, w = (b - a) * wide(y);
                cut(m, w - 0.008, tall - 0.008, 0.26, 0.02, times(stone, soot * r.range(0.85, 1.12)), "ft" + (k === 0 ? "b" : "") + (i === 0 ? "l" : "") + (i === count - 1 ? "r" : ""), k === 0, (px, py, pz, out) => out.set(hx + ((a + b) / 2 + px / wide(y)) * wide(y + py), y + py, front(y + py) - 0.13 + pz));
            }
            for (const e of [-1, 1]) {
                const deep = front(y) - 0.26 - back, parts = k % 2 === 0 ? 2 : 1;
                for (let i = 0; i < parts; i++) cut(m, 0.24, tall - 0.008, deep / parts - 0.008, 0.02, times(stone, soot * r.range(0.85, 1.1)), k === 0 ? "lrtb" : "lrt", false, (px, py, pz, out) => out.set(hx + e * (wide(y + py) - 0.12) + px, y + py, back + (deep * (i + 0.5)) / parts + pz * (front(y + py) - 0.26 - back) / deep));
            }
            // Mortar bed behind the stones.
            cut(m, wide(y) * 2 - 0.05, tall + 0.02, front(y) - back - 0.05, 0.004, times(stone, soot * 0.6), "flr", true, (px, py, pz, out) => out.set(hx + (px / wide(y)) * wide(y + py) * 0.985, y + py, back + (pz / (front(y) - back - 0.05) + 0.5) * (front(y + py) - back - 0.05)));
        }
        const top = stack(m, hx, hz - 0.35, 3.4, roof.ridge + 0.75, 0.95, 0.85, stone, "smoke_0");
        list.push({ name: "smoke_0", x: fx - 0.35, y: top.y, z: fz }, { name: "fire", x: fx + 0.15, y: 0.88, z: fz });

        // Where the great bellows sit, beside the hearth: legs with a rail each, and the block and iron pipe they blow through. Boards, hide and lever
        // move, so they come from models/moving.ts; their hinge is at the block and the lower board lies 0.97 m up.
        const bx = hx + 1.05, bz = hz - 0.1;
        log(m, [bx + 0.02, 1.02, bz, bx - 0.4, 0.90, bz + 0.02], 0.075, iron, { sides: 7, taper: 0.3 });
        beam(m, bx - 0.09, 1.02, bz, bx + 0.05, 1.02, bz, 0.2, 0.15, oak, 0, 0, 1);
        for (const x of [bx + 0.25, bx + 0.95]) {
            for (const e of [-0.27, 0.27]) beam(m, x, 0.05, bz + e * 1.1, x, 0.92, bz + e, 0.09, 0.09, oak, 0, 1, 0, { ends: "" });
            beam(m, x, 0.94, bz - 0.38, x, 0.94, bz + 0.38, 0.08, 0.05, oak, 0, 0, 1);
        }
    });

    // Bracket on the left wall for the bellows' lever; its pin turns at x -2.41, 2.42 m up, z -1.47, across the lever that runs aslant to the smith.
    const wallX = -W / 2 + thick - 0.08;
    beam(m, wallX, 2.62, -1.47, -2.28, 2.62, -1.47, 0.12, 0.13, oak, 0, 0, 1, { ends: "b" });
    beam(m, wallX, 1.95, -1.47, -2.72, 2.58, -1.47, 0.09, 0.1, oak, 0, 0, 1, { ends: "" });
    for (const e of [-1, 1]) m.beam("metal", -2.41 - e * 0.073, 2.38, -1.47 + e * 0.042, -2.41 - e * 0.073, 2.66, -1.47 + e * 0.042, 0.036, 0.01, iron, -e * 0.867, e * 0.498);

    // Anvil on its block, turned a little to the smith. He strikes on the flat face, 0.86 m above the floor he stands on.
    const ax = -1.255, az = 1.03;
    m.frame(ax, 0, az, 0.262);
    log(m, [0, 0.02, 0, 0, 0.3, 0, 0, 0.585, 0], 0.5, times(oak, 0.95), { sides: 14, ends: "b", knobby: 0.03 });
    for (const y of [0.14, 0.46]) m.place("metal", disc[0], 0, y, 0, 0.515, 0.045, 0.515, iron);
    const steel = hex(0x635747);
    const body = shapeOf(s.loft("anvil", [s.station(0, 0.34, 0.24), s.station(0.045, 0.34, 0.24), s.station(0.1, 0.2, 0.155), s.station(0.18, 0.2, 0.15), s.station(0.23, 0.48, 0.18), s.station(0.255, 0.52, 0.2), s.station(0.355, 0.52, 0.2)]));
    m.place("metal", body, 0, 0.575, 0, 1, 1, 1, steel);
    const horn = shapeOf(s.cone("horn", 0.13, 0.3, 0.02));
    m.aim("metal", horn, 0.25, 0.862, 0, 1, 0.06, 0, 0, 1, 0, 1, 1, 1, steel);
    m.block("metal", -0.21, 0.929, 0, 0.03, 0.006, 0.03, rgb(0.004, 0.004, 0.004), 0, 0, true);
    m.frame(0, 0, 0, 0);
    list.push({ name: "anvil", x: ax, y: 0.95, z: az });

    // Slack tub, coal, bench, racks.
    barrel(m, -0.1, 0.04, 0.05, 0.6, 0.62, hex(0x5b4a3b));
    m.place("metal", disc[0], -0.1, 0.6, 0.05, 0.46, 0.02, 0.46, { r: 0.03, g: 0.034, b: 0.036 });
    for (let i = 0; i < 90; i++) {
        const a = r.next() * 6.283, q = Math.sqrt(r.next()), z = r.range(0.07, 0.15);
        m.block("rubble", -2.85 + Math.cos(a) * q * 0.5, 0.07 + (1 - q) * 0.26, 1.92 + Math.sin(a) * q * 0.45, z, z * 0.8, z, rgb(0.017, 0.016, 0.017), r.next() * 3, r.spread(0.6));
    }
    for (let i = 0; i < 3; i++) board(m, 1.5, 0.86, -2.09 - i * 0.2, 3.32, 0.86, -2.09 - i * 0.2, 0.198, 0.07, plank, 0, 0, 1, { tone: () => 0.75 });
    for (const x of [1.65, 3.15]) for (const z of [-2.42, -2.08]) beam(m, x, 0.05, z, x, 0.83, z, 0.11, 0.11, oak, 0, 1, 0, { ends: "" });
    beam(m, 1.6, 0.3, -2.1, 3.2, 0.3, -2.1, 0.1, 0.07, oak);
    for (let i = 0; i < 9; i++) {
        const x = 0.4 + i * 0.32, len = r.range(0.38, 0.5);
        if (i % 3 === 2) {
            // Tongs hang by their joint.
            for (const e of [-1, 1]) {
                m.pole("metal", x + e * 0.035, 1.66 - len, -2.45, x - e * 0.008, 1.64, -2.45, 0.013, iron);
                m.pole("metal", x - e * 0.008, 1.64, -2.45, x + e * 0.022, 1.74, -2.45, 0.018, iron);
            }
            continue;
        }
        log(m, [x, 1.7 + r.spread(0.03), -2.45, x + r.spread(0.02), 1.7 - len, -2.45], 0.034, plank, { sides: 6 });
        m.block("metal", x, 1.7 - len, -2.45, r.range(0.08, 0.17), r.range(0.06, 0.09), 0.065, iron, 0, 0, true);
    }
    beam(m, 0.2, 1.62, -2.49, 3.3, 1.62, -2.49, 0.09, 0.05, oak);
    // Horseshoes on the front beam.
    for (let i = 0; i < 7; i++) {
        const x = -3.3 + i * 0.22 + r.spread(0.02), tilt = r.spread(0.25);
        for (let k = 0; k < 8; k++) {
            const a = Math.PI * (0.15 + 0.7 * (k / 8)) * 1.35 - 0.7 + tilt, b = Math.PI * (0.15 + 0.7 * ((k + 1) / 8)) * 1.35 - 0.7 + tilt;
            m.beam("metal", x + Math.cos(a) * 0.075, 2.5 + Math.sin(a) * 0.085, D / 2, x + Math.cos(b) * 0.075, 2.5 + Math.sin(b) * 0.085, D / 2, 0.028, 0.02, iron);
        }
    }
    board(m, -3.5, 2.6, D / 2 - 0.03, -1.35, 2.61, D / 2 - 0.03, 0.09, 0.03, oak);
    for (const x of [-3.3, -2.4, -1.5]) beam(m, x, 2.56, D / 2 - 0.05, x, 2.8, D / 2 - 0.05, 0.06, 0.03, oak, 0, 0, 1);
    // Wheels waiting for their tyres.
    const wheel = (x: number, y: number, z: number, lean: number): void => {
        const R = 0.5, p: number[] = [], c = Math.cos(lean), q = Math.sin(lean), at = (a: number, k: number): number[] => [x + Math.cos(a) * k, y + Math.sin(a) * k * c, z + Math.sin(a) * k * q];
        for (let i = 0; i <= 24; i++) p.push(...at((i / 24) * Math.PI * 2, R));
        hewn(m, p, 0.095, 0.085, plank, 0, -q, c, { ends: "", step: 9, wane: 0.012 });
        for (let i = 0; i < 10; i++) {
            const a = (i / 10) * Math.PI * 2 + 0.1, u = at(a, 0.08), v = at(a, R - 0.03);
            beam(m, u[0], u[1], u[2], v[0], v[1], v[2], 0.052, 0.042, plank, 0, c, -q, { ends: "", step: 9 });
        }
        log(m, [x, y - q * -0.11, z - 0.11, x, y - q * 0.11, z + 0.11], 0.19, oak, { sides: 10, ends: "ab" });
    };
    wheel(3.15, 0.56, 3.14, -0.24);
    wheel(2.3, 0.56, 3.32, -0.3);
    for (let i = 0; i < 22; i++) {
        const x = 4.3 + (i % 5) * 0.135 + r.spread(0.02), y = 0.1 + Math.floor(i / 5) * 0.12;
        log(m, [x, y, -2.25 + r.spread(0.08), x, y, -0.95 + r.spread(0.1)], 0.128, hex(0x6d5a47), { sides: 7, ends: "ab", set: [0, 3, 12, 13], knobby: 0.25 });
    }
    // Slag and scale swept out of the door.
    for (let i = 0; i < 120; i++) {
        const a = r.next() * 6.283, q = Math.sqrt(r.next()), z = r.range(0.03, 0.1);
        m.block("rubble", -2.5 + Math.cos(a) * q * 1.0, 0.05 + z * 0.2, D / 2 + 1.0 + Math.sin(a) * q * 0.7, z, z * 0.7, z, r.chance(0.3) ? rgb(0.1, 0.05, 0.03) : rgb(0.035, 0.033, 0.033), r.next() * 3, r.spread(0.6));
    }
    // Hanging sign: a hammer on an oak board.
    m.frame(-W / 2 + 0.16, 0, D / 2 + 0.02, 0);
    m.beam("metal", 0, 2.5, -0.05, 0, 2.5, 0.98, 0.035, 0.035, iron, 1, 0);
    m.beam("metal", 0, 2.2, -0.02, 0, 2.47, 0.5, 0.022, 0.022, iron, 1, 0);
    for (const z of [0.3, 0.8]) m.pole("metal", 0, 2.36, z, 0, 2.5, z, 0.012, iron);
    for (let i = 0; i < 3; i++) board(m, 0, 1.88 + i * 0.185, 0.2, 0, 1.88 + i * 0.185, 0.9, 0.183, 0.035, hex(0x5a5146), 1, 0);
    for (const e of [-1, 1]) {
        m.beam("metal", e * 0.022, 1.88, 0.5, e * 0.022, 2.2, 0.58, 0.04, 0.01, hex(0xb8a06a), e, 0);
        m.beam("metal", e * 0.024, 2.17, 0.44, e * 0.024, 2.24, 0.72, 0.09, 0.012, hex(0xb8a06a), e, 0);
    }
    m.frame(0.35, 0, D / 2 - 0.02, 0);
    lantern(m, 0, 2.05, 0.03, list, "lamp_0");
    m.frame(0, 0, 0, 0);
    m.settle(0.09, 6);
    const root = shaded(m, "smithy", { radius: 5, samples: 64 });
    marker(root, list);
    console.log("smithy", m.triangles());
    return root;
}

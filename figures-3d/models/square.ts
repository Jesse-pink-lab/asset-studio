// The market square: stalls, well, cross, tables outside the inn, bunting. World coordinates.
import { Object3D, Vector3 } from "three";
import { groundHeight, siteHeight } from "../src/world/height";
import { site, stalls, WELL } from "../src/world/layout";
import { disc, hex, Model, Tint, vary } from "./lib/kit";
import { ashlar, beam, cut, pegs, times } from "./lib/build";
import { shingleRoof } from "./lib/roof";
import { turnedStone } from "./lib/walls";
import { Rng } from "../src/world/noise";
import { darkOak, greyOak, oak } from "./lib/house";
import { bench, cream, madder, moss, stall, table, weld, woad } from "./lib/props";
import { groundPatch } from "./flume";

/** A ring of wedge stones round the upright axis, `h` high from y0. Its joints are bedded in mortar and every stone is worn on its own. */
function ring(m: Model, ri: number, ro: number, y0: number, h: number, count: number, shift: number, t: Tint, inside: Tint, sides: string, plain = false): void {
    const mid = (ri + ro) / 2, deep = ro - ri, at = (a0: number) => (x: number, y: number, z: number, out: Vector3): void => { const a = a0 + x / mid, q = mid + z; out.set(Math.sin(a) * q, y0 + h / 2 + y, Math.cos(a) * q); };
    const bed = 16, long = (Math.PI * 2 * mid) / bed;
    for (let i = 0; i < bed; i++) {
        cut(m, long * 1.01, h + 0.004, deep - 0.012, 0.003, times(t, 1.45), "f", true, at(((i + 0.5) / bed) * Math.PI * 2));
        cut(m, long * 1.01, h + 0.004, deep - 0.012, 0.003, times(inside, 0.8), "k", true, at(((i + 0.5) / bed) * Math.PI * 2));
    }
    // Stones of uneven length, joints broken from course to course.
    const parts = Array.from({ length: count }, () => m.rng.range(0.72, 1.3)), sum = parts.reduce((n, q) => n + q, 0);
    let a = shift;
    for (const q of parts) {
        const turn = (q / sum) * Math.PI * 2, w = turn * mid - 0.01, out = 0.004 + 0.016 * m.rng.next(), tone = vary(t, m.rng, 0.16), place = at(a + turn / 2);
        cut(m, w, h - 0.012, deep, 0.024, tone, sides, plain, (x, y, z, o) => place(x, y, z + out, o));
        cut(m, w, h - 0.012, deep, 0.024, vary(inside, m.rng, 0.12), "k", plain, place);
        a += turn;
    }
}

/** The village well: a curb of wedge stones worn by a hundred years of ropes and elbows, posts, and a shingled roof. The windlass is a moving part. */
function well(m: Model, r: Rng, wy: number): void {
    const stone = hex(0xa39a88), dressed = hex(0xb0a690), wet = (k: number): Tint => times(hex(0x6d6f5e), 0.16 + 0.34 * k);
    m.frame(WELL.x, wy, WELL.z, WELL.ry);
    ring(m, 0.75, 1.07, -0.16, 0.28, 13, 0.2, times(stone, 0.8), wet(0), "f");
    ring(m, 0.75, 1.06, 0.12, 0.225, 14, 1.1, times(stone, 0.93), wet(0.3), "f");
    ring(m, 0.75, 1.06, 0.345, 0.21, 13, 0.6, stone, wet(0.7), "f");
    ring(m, 0.75, 1.05, 0.555, 0.12, 15, 2.0, stone, wet(1.1), "f");
    ring(m, 0.72, 1.09, 0.675, 0.125, 9, 0.35, dressed, times(dressed, 0.7), "ft", true);
    // Black water, a little below the rim of the ground.
    m.place("stone", disc[0], 0, -0.2, 0, 1.55, 0.3, 1.55, { r: 0.02, g: 0.02, b: 0.02 });
    m.place("metal", disc[0], 0, 0.1, 0, 1.52, 0.02, 1.52, { r: 0.02, g: 0.032, b: 0.03 });
    const wood = hex(0x8a7a66), worn = hex(0x9c8f7d);
    for (const e of [-1, 1]) {
        // Each post stands on its own stone against the curb.
        beam(m, e * 1.02, -0.2, 0, e * 1.02, 2.3, 0, 0.17, 0.17, wood, 1, 0);
        beam(m, e * 1.0, 1.62, 0, e * 0.5, 2.2, 0, 0.09, 0.11, wood, 0, 1);
        for (const f of [-1, 1]) beam(m, e * 1.02, 1.86, 0, e * 1.02, 2.2, f * 0.6, 0.09, 0.09, wood, 1, 0);
        beam(m, e * 1.02, 2.2, -0.86, e * 1.02, 2.2, 0.86, 0.12, 0.13, wood, 1, 0);
        for (const f of [-1, 1]) beam(m, e * 1.02, 2.2, f * 0.84, e * 1.02, 3.0, f * 0.04, 0.09, 0.09, wood, 1, 0);
        pegs(m, e * 1.02, 2.2, 0.09, 0.03, 0.03, worn);
    }
    for (const f of [-1, 1]) beam(m, -1.24, 2.25, f * 0.78, 1.24, 2.25, f * 0.78, 0.09, 0.09, wood, 0, f);
    beam(m, -1.24, 2.95, 0, 1.24, 2.95, 0, 0.11, 0.13, wood, 0, 1);
    shingleRoof(m, { x0: -1.34, x1: 1.34, front: 1.0, back: -1.0, eaveFront: 2.13, eaveBack: 2.13, ridge: 3.1, ridgeZ: 0, sag: 0.03, seed: 5.3 }, hex(0x7a6a58), { wide: 0.14, show: 0.17, thick: 0.018, barge: hex(0x6c5d4c), moss: 0.7, tails: false });
    // A trough for beasts, hollowed from one block, with a chip out of its corner.
    const c = Math.cos(0.4), n = Math.sin(0.4), tx = 1.62, tz = 1.06, lx = (x: number, z: number): number => tx + x * c + z * n, lz = (x: number, z: number): number => tz - x * n + z * c;
    for (const e of [-1, 1]) {
        ashlar(m, lx(0, e * 0.24), 0.14, lz(0, e * 0.24), 1.16, 0.46, 0.11, stone, "fklrt", { round: 0.03, plain: true, turn: 0.4 });
        ashlar(m, lx(e * 0.53, 0), 0.135, lz(e * 0.53, 0), 0.11, 0.45, 0.4, stone, "fklrt", { round: 0.03, plain: true, turn: 0.4 });
    }
    m.block("metal", tx, 0.26, tz, 1.0, 0.02, 0.4, { r: 0.05, g: 0.065, b: 0.06 }, 0.4, 0, true);
    void r;
}

/** Market cross: three worn steps, a socket stone, an eight-sided shaft and a small carved head. */
function cross(m: Model, cx: number, cy: number, cz: number): void {
    const stone = hex(0xa79c88), dressed = hex(0xb8ae98);
    m.frame(cx, cy, cz, 0.3);
    for (let k = 0; k < 3; k++) {
        const half = 1.25 - k * 0.36, y = 0.08 + k * 0.23;
        for (let s = 0; s < 4; s++) {
            const a = s * Math.PI * 0.5, long = half * 2 - 0.42, parts = [0.3 + m.rng.spread(0.05), 0.36 + m.rng.spread(0.05)];
            parts.push(1 - parts[0] - parts[1]);
            let u = -half;
            // Each side runs over one corner and stops short of the next, like bricks round a chimney.
            for (const q of parts) {
                const w = q * (long + 0.42) - (q === parts[2] ? 0.42 : 0), mid = u + w / 2;
                ashlar(m, Math.cos(a) * mid + Math.sin(a) * (half - 0.21), y, -Math.sin(a) * mid + Math.cos(a) * (half - 0.21), w - 0.008, 0.232, 0.42, times(stone, 0.9 + 0.05 * k), "fltr", { round: 0.045, plain: true, turn: a });
                u += w;
            }
        }
        ashlar(m, 0, y - 0.006, 0, half * 2 - 0.8, 0.232, half * 2 - 0.8, stone, "t", { round: 0.02, plain: true });
    }
    ashlar(m, 0, 0.9, 0, 0.52, 0.48, 0.52, dressed, "fklrt", { round: 0.07, plain: true });
    // The shaft tapers and its corners are cut off.
    const shaft = (y0: number, y1: number, d0: number, d1: number, t: Tint): void => turnedStone(m, 0, 0, [[d0 / 2, y0], [(d0 + (d1 - d0) * 0.33) / 2, y0 + (y1 - y0) * 0.33], [(d0 + (d1 - d0) * 0.66) / 2, y0 + (y1 - y0) * 0.66], [d1 / 2, y1]], t, 8);
    shaft(1.12, 3.52, 0.29, 0.236, dressed);
    turnedStone(m, 0, 0, [[0.118, 3.48], [0.17, 3.54], [0.185, 3.62], [0.15, 3.7], [0.19, 3.78], [0.2, 3.86], [0.01, 3.9]], dressed, 12);
    ashlar(m, 0, 4.16, 0, 0.15, 0.66, 0.13, dressed, "fklrt", { round: 0.03, plain: true });
    for (const e of [-1, 1]) {
        ashlar(m, e * 0.17, 4.27, 0, 0.21, 0.15, 0.128, dressed, "fklrtb", { round: 0.03, plain: true });
        ashlar(m, e * 0.29, 4.27, 0, 0.07, 0.21, 0.14, dressed, "fklrtb", { round: 0.03, plain: true });
    }
    ashlar(m, 0, 4.5, 0, 0.21, 0.07, 0.14, dressed, "fklrtb", { round: 0.03, plain: true });
}

export default function bake(): Object3D {
    const m = new Model(121);
    const g = groundHeight, r = m.rng;
    const colours = [[madder, cream], [woad, cream], [weld, hex(0xe8dcc0)], [moss, cream]];
    for (let i = 0; i < stalls.length; i++) {
        const q = stalls[i];
        m.frame(q.x, g(q.x, q.z), q.z, q.ry);
        stall(m, q.id, colours[i][0], colours[i][1]);
        // Sacks, barrels, crates and tubs are loose: src/life/loose.ts puts them there.
    }
    well(m, r, g(WELL.x, WELL.z));
    cross(m, 25.6, g(25.6, -15.4), -15.4);

    // Outside the inn.
    const inn = site("inn"), iy = siteHeight("inn");
    m.frame(inn.x, iy, inn.z, inn.ry);
    const lift = (x: number, z: number): number => g(inn.x + x, inn.z + z) - iy;
    for (const x of [-3.9, 4.2]) {
        const z = 5.6, y = lift(x, z);
        table(m, x, y, z, 2.1, 0.86, 0.08);
        bench(m, x, y, z + 0.78, 2.0, 0.08);
        bench(m, x, y, z - 0.78, 2.0, 0.08);
    }
    // Barrels, cups and jugs come from the factory: src/life/goods.ts and loose.ts.
    bench(m, -1.55, lift(-1.5, 4.1), 4.12, 1.6, 0);
    // Sign bracket; the board hangs from it as a moving part.
    m.beam("timber", 2.35, 3.5, 3.55, 2.35, 3.5, 5.0, 0.12, 0.12, darkOak, 1, 0);
    m.beam("timber", 2.35, 2.95, 3.6, 2.35, 3.45, 4.35, 0.08, 0.08, darkOak, 1, 0);

    // Village tree seat.
    const ex = 15.6, ez = -11.8, ey = g(ex, ez);
    m.frame(ex, ey, ez, 0);
    for (let i = 0; i < 8; i++) {
        const a = (i / 8) * Math.PI * 2, b = ((i + 1) / 8) * Math.PI * 2;
        for (const q of [0.95, 1.18]) m.beam("board", Math.cos(a) * q, 0.47, Math.sin(a) * q, Math.cos(b) * q, 0.47, Math.sin(b) * q, 0.21, 0.05, greyOak, 0, 0, 1);
        m.beam("timber", Math.cos(a) * 1.05, -0.1, Math.sin(a) * 1.05, Math.cos(a) * 1.05, 0.45, Math.sin(a) * 1.05, 0.09, 0.09, oak);
    }

    m.frame(0, 0, 0, 0);
    // Bunting from the inn to the elm, the smithy side and house C.
    const lines: number[][] = [[21.6, 6.4, -28.9, 16.6, 6.6, -12.6], [28.2, 6.4, -28.9, 37.6, 5.2, -13.4], [16.9, 6.4, -12.2, 37.4, 5.1, -11.6]];
    const flags = [madder, weld, woad, cream, moss];
    const batch = m.batch("flag");
    for (const l of lines) {
        const len = Math.hypot(l[3] - l[0], l[5] - l[2]), n = Math.round(len / 0.52), dx = (l[3] - l[0]) / len, dz = (l[5] - l[2]) / len;
        let px = l[0], py = l[1], pz = l[2];
        for (let i = 1; i <= n; i++) {
            const u = i / n, q = l[0] + (l[3] - l[0]) * u, z = l[2] + (l[5] - l[2]) * u, y = l[1] + (l[4] - l[1]) * u - 1.15 * Math.sin(u * Math.PI);
            m.pole("cloth", px, py, pz, q, y, z, 0.014, hex(0x9a8a68));
            // Rags left over from the dyer: faded by a summer outside, no two alike, here and there one has blown away.
            const dyed = flags[i % flags.length], fade = m.rng.range(0.28, 0.6), dim = m.rng.range(0.5, 0.78), t = { r: (dyed.r + (cream.r * 0.7 - dyed.r) * fade) * dim, g: (dyed.g + (cream.g * 0.66 - dyed.g) * fade) * dim, b: (dyed.b + (cream.b * 0.6 - dyed.b) * fade) * dim }, b = batch.pos.length / 3, big = m.rng.range(0.72, 1.08), long = m.rng.range(0.7, 1.12), gone = m.rng.chance(0.09);
            const cx2 = (px + q) / 2, cy2 = (py + y) / 2, cz2 = (pz + z) / 2;
            for (let k = 0; k <= 3 && !gone; k++) {
                const v = k / 3, w = 0.16 * big * (1 - v);
                for (const e of [-1, 1]) {
                    batch.pos.push(cx2 + dx * w * e, cy2 - 0.005 - v * 0.34 * long, cz2 + dz * w * e);
                    batch.nor.push(-dz, 0, dx);
                    batch.uv.push(0.2 + e * w, v * 0.72);
                    batch.col.push(t.r, t.g, t.b, 1);
                }
            }
            for (let k = 0; k < 3 && !gone; k++) batch.idx.push(b + k * 2, b + k * 2 + 2, b + k * 2 + 1, b + k * 2 + 1, b + k * 2 + 2, b + k * 2 + 3);
            px = q;
            py = y;
            pz = z;
        }
    }
    const root = m.finish("square", { radius: 1.6, samples: 32, ground: false, blockers: [groundPatch(12, 40, -36, -4, 0.8)] });
    console.log("square", m.triangles());
    return root;
}

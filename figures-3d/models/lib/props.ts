// Everyday things: stalls, baskets, fences, benches. Each is laid in the model's current frame.
import { LAID } from "./laid";
import { NECKS, SACKS } from "./sacks";
import { Vector3 } from "three";
import * as s from "clay/modeling";
import { ball, bead, disc, hex, leaf, Model, Shape, shapeOf, Tint, vary } from "./kit";
import { darkOak, greyOak, oak, paleOak, strawNew } from "./house";

export const linen = hex(0xcbbb98), madder = hex(0x93392c), woad = hex(0x3d5a7a), weld = hex(0xc49a3c), moss = hex(0x5c6b3a), cream = hex(0xe0d6bd);

const lazy = new Map<string, Shape>();
function shape(name: string, turns: number, make: () => s.Part): Shape {
    const had = lazy.get(name);
    if (had !== undefined) return had;
    const made: Shape[] = [];
    s.detail(turns, () => { made.push(shapeOf(make())); });
    lazy.set(name, made[0]);
    return made[0];
}
const bowl = (): Shape => shape("basket", 14, () => s.shell(s.loft("basket", [s.station(0, 0.72, 0.72), s.station(0.5, 0.94, 0.94), s.station(1, 1, 1)]), 0.05, "end"));
/** One full sack, for things that carry one. */
export const sackShape = (): Shape => SACKS[0];
const loaf = (): Shape => shape("loaf", 12, () => s.dome("loaf", 1, 0.55));
const potShape = (): Shape => shape("pot", 16, () => s.shell(s.loft("pot", [s.station(0, 0.5, 0.5), s.station(0.3, 0.94, 0.94), s.station(0.55, 1, 1), s.station(0.82, 0.6, 0.6), s.station(1, 0.72, 0.72)]), 0.05, "end"));

export function crate(m: Model, x: number, y: number, z: number, w: number, h: number, d: number, turn: number, t: Tint = paleOak): void {
    const c = Math.cos(turn), n = Math.sin(turn);
    const at = (lx: number, lz: number): number[] => [x + lx * c + lz * n, z - lx * n + lz * c];
    for (let k = 0; k < 3; k++) {
        const v = y + (h * (k + 0.5)) / 3;
        for (const e of [-1, 1]) {
            const a = at(-w / 2, (e * d) / 2), b = at(w / 2, (e * d) / 2);
            m.beam("board", a[0], v, a[1], b[0], v, b[1], h / 3 - 0.012, 0.022, t, n * e, c * e);
            const p = at((e * w) / 2, -d / 2), q = at((e * w) / 2, d / 2);
            m.beam("board", p[0], v, p[1], q[0], v, q[1], h / 3 - 0.012, 0.022, t, c * e, -n * e);
        }
    }
    m.block("board", x, y + 0.02, z, w * 0.96, 0.03, d * 0.96, t, turn, 0, true);
    for (const a of [-1, 1]) for (const b of [-1, 1]) {
        const q = at((a * w) / 2, (b * d) / 2);
        m.beam("board", q[0], y, q[1], q[0], y + h, q[1], 0.05, 0.05, t);
    }
}
let round: Shape | undefined;
/** An apple 1 across with its hollow upwards, light enough to pile up by the dozen. */
export function fruit(): Shape {
    if (round === undefined) round = shapeOf(s.surface("fruit", (u, v, out) => {
        const a = u * Math.PI * 2, b = v * Math.PI, q = Math.sin(b) * (1 + 0.1 * Math.cos(b)), y = Math.cos(b) * 0.92 - 0.3 * Math.exp(-Math.pow(b / 0.42, 2));
        out.set(Math.cos(a) * q * 0.5, Math.sin(a) * q * 0.5, y * 0.5);
    }, 10, 8));
    return round;
}
/** A pile of fruit in a round tub: a full bed of it with a rounded top. */
export function pile(m: Model, x: number, y: number, z: number, r: number, high: number, d: number, tints: Tint[]): void {
    const q = m.rng, n = Math.floor((r * r) / (d * d) * 3.4);
    for (let k = 0; k < 2; k++) for (let i = 0; i < (k === 0 ? n : Math.floor(n * 0.45)); i++) {
        const a = i * 2.39996 + k, w = (k === 0 ? 1 : 0.62) * Math.sqrt((i + 0.5) / (k === 0 ? n : n * 0.45)), e = d * (0.88 + 0.2 * q.next()), lean = 0.8;
        m.aim("leafy", fruit(), x + Math.cos(a) * w * r, y + (high * (1 - w * w) + k * d * 0.62) + q.spread(d * 0.1), z + Math.sin(a) * w * r, q.spread(lean), 1, q.spread(lean), 0, 0.1, 1, e, e, e, vary(tints[q.int(tints.length)], q, 0.22));
    }
}
export function heap(m: Model, x: number, y: number, z: number, rx: number, rz: number, high: number, d: number, n: number, t: Tint, look = "leafy"): void {
    const r = m.rng;
    for (let i = 0; i < n; i++) {
        const a = r.next() * 6.283, q = Math.sqrt(r.next());
        m.place(look, bead[0], x + Math.cos(a) * q * rx, y + high * (1 - q * q) + r.next() * d * 0.4, z + Math.sin(a) * q * rz, d, d * 0.95, d, vary(t, r, 0.35), r.next() * 6);
    }
}
export function cabbage(m: Model, x: number, y: number, z: number, d: number, t: Tint): void {
    const r = m.rng;
    m.place("cabbage", ball[0], x, y, z, d * 0.62, d * 0.5, d * 0.62, vary(t, r, 0.2));
    for (let i = 0; i < 13; i++) {
        const a = i * 2.4 + r.spread(0.2), up = 0.35 + 0.85 * (i / 13);
        m.aim("cabbage", leaf, x + Math.cos(a) * d * 0.08, y + 0.01, z + Math.sin(a) * d * 0.08, Math.cos(a), up, Math.sin(a), -Math.cos(a) * up, 1, -Math.sin(a) * up, d * 0.62, d * (0.75 - 0.18 * (i / 13)), d * 0.75, vary(t, r, 0.3));
    }
}
/** Points of a weaver that goes in and out round `n` stakes; one turn, about 1 across. */
const weave: Shape[] = [];
function weaver(odd: number): Shape {
    if (weave.length === 0) for (const e of [0, Math.PI]) weave.push(shapeOf(s.surface("weaver", (u, v, out) => {
        const a = -u * Math.PI * 2, b = v * Math.PI * 2, q = 0.5 + Math.cos(a * 9 + e) * 0.011 + Math.cos(b) * 0.017;
        out.set(Math.cos(a) * q, Math.sin(a) * q, Math.sin(b) * 0.5);
    }, 54, 4)));
    return weave[odd % 2];
}
export function basket(m: Model, x: number, y: number, z: number, d: number, h: number, fill: "apples" | "pears" | "eggs" | "bread" | "greens" | "none"): void {
    // Willow: courses of weavers on eighteen stakes, a plaited rim, dark inside.
    const willow = [hex(0x8a6a3e), hex(0xa08050), hex(0x74582f)], n = Math.round(h / 0.03), wide = (v: number): number => d * (0.72 + 0.28 * Math.pow(v, 0.75));
    m.place("thatch", bowl(), x, y, z, d * 0.95, h * 0.98, d * 0.95, hex(0x3f3120), 0);
    for (let k = 0; k <= n; k++) { const v = k / n; m.place("thatch", weaver(k), x, y + 0.012 + (h - 0.02) * v, z, wide(v), 0.034, wide(v), willow[(k * 7 + 3) % 5 === 0 ? 2 : k % 3 === 0 ? 1 : 0], 0); }
    for (let i = 0; i < 18; i++) { const a = (i / 18) * Math.PI * 2, r0 = wide(0) * 0.5, r1 = wide(1) * 0.5; m.pole("thatch", x + Math.cos(a) * r0, y, z + Math.sin(a) * r0, x + Math.cos(a) * r1, y + h, z + Math.sin(a) * r1, 0.012, willow[2]); }
    for (let i = 0; i < 28; i++) for (const e of [0, 1]) { const a = ((i + e * 0.5) / 28) * Math.PI * 2, b = a + 0.32, r = d * 0.505, o = e === 0 ? 0.012 : -0.008; m.pole("thatch", x + Math.cos(a) * (r + o), y + h + 0.004, z + Math.sin(a) * (r + o), x + Math.cos(b) * (r - o), y + h + 0.018, z + Math.sin(b) * (r - o), 0.017, willow[e]); }
    const top = y + h * 0.78;
    if (fill === "apples") pile(m, x, top + h * 0.10, z, d * 0.4, 0.075, 0.068, [hex(0xd0483a), hex(0xc23a2c), hex(0xd89a4a)]);
    if (fill === "pears") pile(m, x, top + h * 0.10, z, d * 0.4, 0.075, 0.068, [hex(0xd6d86a), hex(0xe2ce6c), hex(0xc4d062)]);
    if (fill === "eggs") heap(m, x, top, z, d * 0.36, d * 0.36, 0.05, 0.06, 40, hex(0xdac4a2), "clay");
    if (fill === "greens") for (let i = 0; i < 5; i++) cabbage(m, x + m.rng.spread(d * 0.24), top, z + m.rng.spread(d * 0.24), 0.2, hex(0x6f8f4a));
    if (fill === "bread") for (let i = 0; i < 8; i++) m.place("clay", loaf(), x + m.rng.spread(d * 0.28), top + m.rng.next() * 0.09, z + m.rng.spread(d * 0.28), 0.2, 0.14, 0.13, vary(hex(0xb57f42), m.rng, 0.2), m.rng.next() * 6);
}
export function sack(m: Model, x: number, y: number, z: number, d: number, h: number, t: Tint = linen): void {
    const k = m.rng.int(SACKS.length), a = m.rng.next() * 6.28, n = NECKS[k];
    m.place("sack", SACKS[k], x, y, z, d, h, d, vary(t, m.rng, 0.16), a);
    m.place("timber", disc[0], x + (n[0] * Math.cos(a) + n[2] * Math.sin(a)) * d, y + n[1] * h, z + (n[2] * Math.cos(a) - n[0] * Math.sin(a)) * d, d * 0.17, 0.022, d * 0.17, greyOak);
}
/** A full sack lying on its side, about 0.85 m long. */
export function laidSack(m: Model, x: number, y: number, z: number, size: number, turn: number, t: Tint = linen): void {
    m.place("sack", LAID[m.rng.int(LAID.length)], x, y, z, size, size, size, vary(t, m.rng, 0.16), turn);
}
export function pot(m: Model, x: number, y: number, z: number, d: number, h: number, t: Tint): void {
    m.place("clay", potShape(), x, y, z, d, h, d, vary(t, m.rng, 0.18), m.rng.next() * 6);
}
export function bench(m: Model, x: number, y: number, z: number, len: number, turn: number, high = 0.46): void {
    const c = Math.cos(turn), n = Math.sin(turn);
    m.beam("board", x - (c * len) / 2, y + high, z + (n * len) / 2, x + (c * len) / 2, y + high, z - (n * len) / 2, 0.3, 0.06, paleOak, 0, 0, 1);
    for (const e of [-0.4, 0.4]) for (const g of [-1, 1]) {
        const px = x + c * len * e, pz = z - n * len * e;
        m.beam("timber", px + n * 0.14 * g, y, pz + c * 0.14 * g, px + n * 0.08 * g, y + high, pz + c * 0.08 * g, 0.07, 0.07, oak);
    }
}
export function table(m: Model, x: number, y: number, z: number, len: number, wide: number, turn: number): void {
    const c = Math.cos(turn), n = Math.sin(turn);
    for (let k = 0; k < 4; k++) {
        const o = (k - 1.5) * (wide / 4);
        m.beam("board", x - (c * len) / 2 + n * o, y + 0.74, z + (n * len) / 2 + c * o, x + (c * len) / 2 + n * o, y + 0.74, z - (n * len) / 2 + c * o, wide / 4 - 0.01, 0.06, paleOak, 0, 0, 1);
    }
    for (const e of [-0.38, 0.38]) {
        const px = x + c * len * e, pz = z - n * len * e;
        for (const g of [-1, 1]) m.beam("timber", px + n * wide * 0.42 * g, y, pz + c * wide * 0.42 * g, px - n * wide * 0.2 * g, y + 0.72, pz - c * wide * 0.2 * g, 0.09, 0.09, oak, c, -n);
        m.beam("timber", px - n * wide * 0.4, y + 0.68, pz - c * wide * 0.4, px + n * wide * 0.4, y + 0.68, pz + c * wide * 0.4, 0.09, 0.08, oak);
    }
}

/** Market stall in the current frame: open side toward +Z. */
export function stall(m: Model, kind: string, a: Tint, b: Tint): void {
    const w = 2.9, d = 1.7, front = 2.1, back = 2.62;
    for (const x of [-w / 2, w / 2]) {
        m.pole("timber", x, -0.2, d / 2, x, front, d / 2, 0.085, paleOak);
        m.pole("timber", x, -0.2, -d / 2, x, back, -d / 2, 0.085, paleOak);
        m.pole("timber", x, front - 0.02, d / 2 + 0.35, x, back + 0.02, -d / 2 - 0.12, 0.06, paleOak);
    }
    m.pole("timber", -w / 2 - 0.15, front, d / 2, w / 2 + 0.15, front, d / 2, 0.06, paleOak);
    m.pole("timber", -w / 2 - 0.15, back, -d / 2, w / 2 + 0.15, back, -d / 2, 0.06, paleOak);
    // Striped awning with a scalloped valance. UV y is how loose the cloth is.
    const n = 10, sw = (w + 0.4) / n;
    const batch = m.batch("awning");
    const v = new Vector3(), q = new Vector3();
    for (let i = 0; i < n; i++) {
        const t = i % 2 === 0 ? a : b;
        const x0 = -w / 2 - 0.2 + i * sw;
        const rows = 7;
        const base = batch.pos.length / 3;
        for (let k = 0; k <= rows; k++) {
            const u = k / rows;
            const z = -d / 2 - 0.15 + u * (d + 0.55), y = back + 0.06 - u * (back - front) - 0.09 * Math.sin(u * Math.PI);
            for (let e = 0; e <= 2; e++) {
                const sag = 0.02 * Math.sin((e / 2) * Math.PI);
                m.point(x0 + (e / 2) * sw, y - sag, z, v);
                batch.pos.push(v.x, v.y, v.z);
                m.dir(0, 0.96, 0.26, q);
                batch.nor.push(q.x, q.y, q.z);
                batch.uv.push(x0 + (e / 2) * sw, 0.3 * u);
                batch.col.push(t.r, t.g, t.b, 1);
            }
        }
        for (let k = 0; k < rows; k++) for (let e = 0; e < 2; e++) {
            const p = base + k * 3 + e;
            batch.idx.push(p, p + 3, p + 1, p + 1, p + 3, p + 4);
        }
        const vb = batch.pos.length / 3;
        for (let k = 0; k <= 3; k++) for (let e = 0; e <= 4; e++) {
            const u = e / 4, drop = 0.27 * (0.72 + 0.28 * Math.sin(u * Math.PI));
            m.point(x0 + u * sw, front - 0.03 - drop * (k / 3), d / 2 + 0.4, v);
            batch.pos.push(v.x, v.y, v.z);
            m.dir(0, 0, 1, q);
            batch.nor.push(q.x, q.y, q.z);
            batch.uv.push(x0 + u * sw, 0.3 + 0.7 * (k / 3));
            batch.col.push(t.r, t.g, t.b, 1);
        }
        for (let k = 0; k < 3; k++) for (let e = 0; e < 4; e++) {
            const p = vb + k * 5 + e;
            batch.idx.push(p, p + 5, p + 1, p + 1, p + 5, p + 6);
        }
    }
    // Counter on trestles with a cloth skirt.
    for (let k = 0; k < 4; k++) m.beam("board", -w / 2 + 0.1, 0.86, d / 2 - 0.14 - k * 0.2, w / 2 - 0.1, 0.86, d / 2 - 0.14 - k * 0.2, 0.195, 0.045, paleOak, 0, 0, 1);
    for (const x of [-w / 2 + 0.3, w / 2 - 0.3]) for (const z of [d / 2 - 0.1, d / 2 - 0.75]) m.beam("timber", x, 0, z, x, 0.84, z, 0.08, 0.08, oak);
    m.sheet("cloth", new Vector3(-w / 2 + 0.08, 0.1, d / 2 - 0.02), new Vector3(w / 2 - 0.08, 0.1, d / 2 - 0.02), new Vector3(w / 2 - 0.08, 0.85, d / 2 - 0.02), new Vector3(-w / 2 + 0.08, 0.85, d / 2 - 0.02), 0.14, blendDown(a), 0.05);
    const z0 = d / 2 - 0.42, y = 0.885, r = m.rng;
    // The goods themselves come from the factory: src/life/goods.ts.
    if (kind === "cloth") {
        const dyes = [madder, woad, weld, moss, cream, hex(0x6d4460), hex(0xa8623a)];
        for (let i = 0; i < 4; i++) {
            const x = -1.05 + i * 0.7, t = dyes[(i * 2 + 1) % dyes.length];
            m.sheet("cloth", new Vector3(x - 0.25, 1.18, -d / 2 + 0.12), new Vector3(x + 0.25, 1.18, -d / 2 + 0.12), new Vector3(x + 0.25, 2.42, -d / 2 + 0.12), new Vector3(x - 0.25, 2.42, -d / 2 + 0.12), 0.12, t, 0.07);
        }
    } else if (kind === "bread") {
        for (let i = 0; i < 7; i++) m.pole("clay", -1.0 + i * 0.3, 2.0, 0.1, -1.0 + i * 0.3 + r.spread(0.02), 1.66 + r.spread(0.05), 0.1, 0.05, vary(hex(0x8f3f2c), r, 0.15));
        m.pole("timber", -1.2, 2.02, 0.1, 1.2, 2.02, 0.1, 0.03, oak);
    } else {
        // The potter's wares can be broken: they are loose, see src/life/loose.ts.
        m.sheet("cloth", new Vector3(-1.1, y + 0.012, z0 + 0.3), new Vector3(1.1, y + 0.012, z0 + 0.3), new Vector3(1.1, y + 0.012, z0 - 0.34), new Vector3(-1.1, y + 0.012, z0 - 0.34), 0.2, hex(0x8a7a5a), 0.004);
    }
}
function blendDown(t: Tint): Tint { return { r: t.r * 0.7 + 0.1, g: t.g * 0.7 + 0.09, b: t.b * 0.7 + 0.07 }; }
export function rod1(): Shape { return shape("rod1", 9, () => s.cylinder("rod1", 1, 1)); }

/** Split-rail fence through ground points. */
export function railFence(m: Model, pts: number[][], ground: (x: number, z: number) => number, rails = 2, t: Tint = greyOak): void {
    for (let i = 0; i < pts.length - 1; i++) {
        const a = pts[i], b = pts[i + 1], len = Math.hypot(b[0] - a[0], b[1] - a[1]), n = Math.max(1, Math.round(len / 2.1));
        for (let k = 0; k < n; k++) {
            const x0 = a[0] + ((b[0] - a[0]) * k) / n, z0 = a[1] + ((b[1] - a[1]) * k) / n, x1 = a[0] + ((b[0] - a[0]) * (k + 1)) / n, z1 = a[1] + ((b[1] - a[1]) * (k + 1)) / n;
            const y0 = ground(x0, z0), y1 = ground(x1, z1);
            m.beam("timber", x0, y0 - 0.3, z0, x0 + m.rng.spread(0.05), y0 + 1.12 + m.rng.spread(0.06), z0 + m.rng.spread(0.05), 0.13, 0.13, t);
            for (let q = 0; q < rails; q++) {
                const h = 0.42 + (q * 0.52 * 2) / rails;
                m.beam("timber", x0, y0 + h + m.rng.spread(0.05), z0, x1, y1 + h + m.rng.spread(0.05), z1, 0.1, 0.07, t);
            }
        }
        const y = ground(b[0], b[1]);
        m.beam("timber", b[0], y - 0.3, b[1], b[0], y + 1.12, b[1], 0.13, 0.13, t);
    }
}
/** Woven hazel hurdle fence. */
export function wattle(m: Model, pts: number[][], ground: (x: number, z: number) => number, high = 0.86): void {
    const t = hex(0x7a6347);
    for (let i = 0; i < pts.length - 1; i++) {
        const a = pts[i], b = pts[i + 1], len = Math.hypot(b[0] - a[0], b[1] - a[1]), n = Math.max(2, Math.round(len / 0.42));
        const nx = -(b[1] - a[1]) / len, nz = (b[0] - a[0]) / len;
        const rows = Math.round(high / 0.085);
        for (let k = 0; k <= n; k++) {
            const x = a[0] + ((b[0] - a[0]) * k) / n, z = a[1] + ((b[1] - a[1]) * k) / n, y = ground(x, z);
            m.pole("timber", x, y - 0.2, z, x + m.rng.spread(0.03), y + high + 0.1 + m.rng.next() * 0.14, z + m.rng.spread(0.03), 0.045, t);
            if (k === n) continue;
            const x1 = a[0] + ((b[0] - a[0]) * (k + 1)) / n, z1 = a[1] + ((b[1] - a[1]) * (k + 1)) / n, y1 = ground(x1, z1);
            for (let r = 0; r < rows; r++) {
                const s0 = ((k + r) % 2 === 0 ? 1 : -1) * 0.026, h = 0.06 + r * 0.085 + m.rng.spread(0.012);
                m.pole("timber", x + nx * s0, y + h, z + nz * s0, x1 - nx * s0, y1 + h, z1 - nz * s0, 0.035, vary(t, m.rng, 0.2));
            }
        }
    }
}
/** Low dry-stone wall. */
export function dryWall(m: Model, pts: number[][], ground: (x: number, z: number) => number, high: number, t: Tint): void {
    for (let i = 0; i < pts.length - 1; i++) {
        const a = pts[i], b = pts[i + 1], len = Math.hypot(b[0] - a[0], b[1] - a[1]), dx = (b[0] - a[0]) / len, dz = (b[1] - a[1]) / len;
        const turn = Math.atan2(-dz, dx);
        for (let r = 0; r < Math.round(high / 0.17); r++) {
            let u = m.rng.next() * 0.2;
            while (u < len) {
                const w = m.rng.range(0.22, 0.52), c = Math.min(len, u + w / 2);
                const x = a[0] + dx * c, z = a[1] + dz * c, y = ground(x, z) - 0.06 + r * 0.17 + 0.085;
                for (const e of [-1, 1]) m.block("stone", x - dz * 0.12 * e, y, z + dx * 0.12 * e, w, 0.175, 0.27, t, turn + m.rng.spread(0.06), m.rng.spread(0.04));
                u += w;
            }
        }
        for (let u = 0.15; u < len; u += 0.24) {
            const x = a[0] + dx * u, z = a[1] + dz * u;
            m.block("stone", x, ground(x, z) + high + 0.06, z, 0.2, 0.3, 0.46, t, turn + m.rng.spread(0.1), m.rng.spread(0.18));
        }
    }
}
export function logPile(m: Model, x: number, y: number, z: number, turn: number, long: number, rows: number): void {
    const c = Math.cos(turn), n = Math.sin(turn), bark = hex(0x6d5843);
    for (let r = 0; r < rows; r++) for (let i = 0; i < Math.round(long / 0.17) - (r % 2); i++) {
        const u = -long / 2 + 0.09 + (i + (r % 2) * 0.5) * 0.17, h = y + 0.08 + r * 0.145, o = m.rng.spread(0.03), d = m.rng.range(0.13, 0.17);
        m.pole("timber", x + c * u + n * (-0.24 + o), h, z - n * u + c * (-0.24 + o), x + c * u + n * (0.24 + o), h, z - n * u + c * (0.24 + o), d, bark);
        m.aim("board", disc[0], x + c * u + n * (0.24 + o), h, z - n * u + c * (0.24 + o), n, 0, c, 0, 1, 0, d * 0.84, 0.006, d * 0.84, hex(0xc4a273));
        m.aim("board", disc[0], x + c * u - n * (0.24 - o), h, z - n * u - c * (0.24 - o), -n, 0, -c, 0, 1, 0, d * 0.84, 0.006, d * 0.84, hex(0xc4a273));
    }
}
export function haystack(m: Model, x: number, y: number, z: number, d: number, h: number): void {
    const cone = shape("stack", 20, () => s.displace(s.loft("stack", [s.station(0, 0.86, 0.86), s.station(0.3, 1, 1), s.station(0.6, 0.78, 0.78), s.station(0.88, 0.3, 0.3), s.station(1, 0.06, 0.06)]), 0.03, 0.3, { step: 0.1 }));
    m.place("thatch", cone, x, y, z, d, h, d, strawNew, m.rng.next() * 6);
    const p = new Vector3(), q = new Vector3(), n = new Vector3(), r = m.rng;
    for (let i = 0; i < 1500; i++) {
        const a = r.next() * 6.283, v = r.next();
        const rad = (v < 0.3 ? 0.86 + 0.14 * (v / 0.3) : v < 0.6 ? 1 - 0.22 * ((v - 0.3) / 0.3) : v < 0.88 ? 0.78 - 0.48 * ((v - 0.6) / 0.28) : 0.3 - 0.24 * ((v - 0.88) / 0.12)) * d * 0.5;
        m.point(x + Math.cos(a) * rad, y + v * h, z + Math.sin(a) * rad, p);
        m.dir(Math.cos(a) * 0.5 + r.spread(0.4), -0.8, Math.sin(a) * 0.5 + r.spread(0.4), q).normalize();
        m.dir(Math.cos(a), 0.5, Math.sin(a), n).normalize();
        m.straw("thatch", p, q, n, r.range(0.15, 0.4), 0.018, strawNew);
    }
    m.pole("timber", x, y + h - 0.2, z, x, y + h + 0.5, z, 0.06, darkOak);
}
export function tombstone(m: Model, x: number, y: number, z: number, turn: number, kind: number): void {
    const t = vary(hex(0x9a968a), m.rng, 0.2), lean = m.rng.spread(0.09);
    if (kind === 0) {
        m.block("stone", x, y + 0.36, z, 0.5, 0.82, 0.12, t, turn, lean, true);
        m.aim("stone", disc[0], x + Math.sin(lean) * -0.7, y + 0.74, z, Math.sin(turn), 0, Math.cos(turn), 0, 1, 0, 0.5, 0.12, 0.5, t);
    } else if (kind === 1) {
        m.block("stone", x, y + 0.5, z, 0.16, 1.15, 0.14, t, turn, lean, true);
        m.block("stone", x, y + 0.72, z, 0.62, 0.16, 0.14, t, turn, lean, true);
        m.block("stone", x, y + 0.03, z, 0.5, 0.2, 0.36, t, turn, 0, true);
    } else m.block("stone", x, y + 0.3, z, 0.56, 0.72, 0.14, t, turn, lean, false);
}

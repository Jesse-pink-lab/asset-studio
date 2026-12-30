// Colours, named marks, and the small things that hang on or stand by a house. Walls are in walls.ts, roofs in roof.ts, surfaces in build.ts.
import { Object3D, Vector3 } from "three";
import * as s from "clay/modeling";
import { ball, bead, disc, hex, leaf, Model, shapeOf, Tint, vary } from "./kit";

export const oak = hex(0x5b4a3b), darkOak = hex(0x43362c), greyOak = hex(0x7d7265), paleOak = hex(0x92805f);
export const rubble = hex(0x938878), warmStone = hex(0xa39279), coolStone = hex(0x858783), iron = hex(0x2f2f32);
/** Iron black from smoke; a warmer shade, since open sky turns grey iron blue. */
const smoked = hex(0x3d3021);
export const strawNew = hex(0xb08d52), strawOld = hex(0x86714f);

export type Anchor = { name: string; x: number; y: number; z: number };

export function marker(root: Object3D, anchors: Anchor[]): void {
    for (const a of anchors) {
        const o = new Object3D();
        o.name = a.name;
        o.position.set(a.x, a.y, a.z);
        root.add(o);
    }
}

/** Leaves and blooms for boxes, beds and creepers. */
export function tuft(m: Model, x: number, y: number, z: number, wide: number, high: number, deep: number, leaves: number, blooms: number, flower: Tint): void {
    const r = m.rng;
    const green = hex(0x55702c);
    for (let i = 0; i < leaves; i++) {
        const px = x + r.spread(wide * 0.5), pz = z + r.spread(deep * 0.5), py = y + r.next() * high;
        const dx = r.spread(1), dy = r.range(0.1, 1.1), dz = r.spread(1) + 0.35;
        const len = r.range(0.08, 0.15);
        m.aim("leafy", leaf, px, py, pz, dx, dy, dz, r.spread(1), 1, 0.4, len * 0.7, len, len, vary(green, r, 0.4));
    }
    for (let i = 0; i < blooms; i++) {
        const d = r.range(0.04, 0.075);
        m.place("leafy", bead[0], x + r.spread(wide * 0.5), y + high * r.range(0.5, 1.05), z + deep * r.range(-0.1, 0.6), d, d * 0.7, d, vary(flower, r, 0.25));
    }
}

/** Lantern on an iron bracket, in a wall frame. */
export function lantern(m: Model, x: number, y: number, z: number, list: Anchor[], name: string): void {
    m.beam("metal", x, y + 0.34, z - 0.02, x, y + 0.34, z + 0.36, 0.03, 0.03, smoked, 1, 0);
    m.beam("metal", x, y + 0.1, z, x, y + 0.33, z + 0.24, 0.022, 0.022, smoked, 1, 0);
    m.pole("metal", x, y + 0.34, z + 0.32, x, y + 0.24, z + 0.32, 0.014, smoked);
    m.place("metal", disc[0], x, y + 0.2, z + 0.32, 0.17, 0.035, 0.17, smoked);
    m.place("metal", disc[0], x, y - 0.06, z + 0.32, 0.17, 0.03, 0.17, smoked);
    for (let i = 0; i < 4; i++) {
        const a = (i + 0.5) * Math.PI * 0.5;
        m.pole("metal", x + Math.cos(a) * 0.07, y - 0.04, z + 0.32 + Math.sin(a) * 0.07, x + Math.cos(a) * 0.07, y + 0.21, z + 0.32 + Math.sin(a) * 0.07, 0.012, smoked);
    }
    m.place("lamp", ball[0], x, y - 0.01, z + 0.32, 0.085, 0.16, 0.085, { r: 1, g: 0.52, b: 0.17 });
    const p = m.point(x, y + 0.08, z + 0.32, new Vector3());
    list.push({ name, x: p.x, y: p.y, z: p.z });
}

/** Barrel standing on its end. */
let barrelShape: ReturnType<typeof shapeOf> | undefined;
export function barrel(m: Model, x: number, y: number, z: number, d: number, h: number, t: Tint): void {
    if (barrelShape === undefined) {
        const made: ReturnType<typeof shapeOf>[] = [];
        s.detail(16, () => { made.push(shapeOf(s.loft("barrel", [s.station(0, 0.8, 0.8), s.station(0.25, 0.96, 0.96), s.station(0.5, 1, 1), s.station(0.75, 0.96, 0.96), s.station(1, 0.8, 0.8)]))); });
        barrelShape = made[0];
    }
    m.place("board", barrelShape, x, y, z, d, h, d, vary(t, m.rng, 0.15), m.rng.next() * 6);
    for (const v of [0.12, 0.3, 0.7, 0.88]) {
        const k = 0.8 + 0.2 * Math.sin(v * Math.PI);
        m.place("metal", disc[0], x, y + h * v - 0.02, z, d * k * 1.025, 0.04, d * k * 1.025, iron);
    }
    m.place("board", disc[0], x, y + h - 0.02, z, d * 0.74, 0.03, d * 0.74, vary(t, m.rng, 0.15));
}

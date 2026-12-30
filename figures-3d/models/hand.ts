// Tools and loads. Each is a named group: the grip sits at the origin and the shaft runs along +Y.
import { Group, Object3D } from "three";
import * as s from "clay/modeling";
import { bead, disc, hex, leaf, Model, Shape, shapeOf } from "./lib/kit";
import { darkOak, greyOak, iron, oak, paleOak, strawNew } from "./lib/house";
import { basket, linen, sackShape } from "./lib/props";
import { smooth } from "../src/world/noise";

const root = new Group();
function done(m: Model, name: string): void {
    const g = m.finish(name, { radius: 0.3, samples: 24, ground: false });
    g.name = name;
    root.add(g);
}
/** A curved skin given as a point for each (u, v), in our own Y-up frame. */
function skin(name: string, at: (u: number, v: number) => [number, number, number], slices: number, stacks: number, flip = false): Shape {
    return shapeOf(s.surface(name, (u, v, out) => { const q = at(flip ? 1 - u : u, v); out.set(q[0], -q[2], q[1]); }, slices, stacks));
}
let apple: Shape | undefined, binding: Shape | undefined;
/** An apple 1 across with its hollow and stalk end upwards, centred. */
function appleShape(): Shape {
    if (apple === undefined) apple = skin("apple", (u, v) => {
        const a = -u * Math.PI * 2, b = v * Math.PI, q = Math.sin(b) * (1 + 0.1 * Math.cos(b)), y = Math.cos(b) * 0.92 - 0.3 * Math.exp(-Math.pow(b / 0.42, 2)) + 0.16 * Math.exp(-Math.pow((Math.PI - b) / 0.36, 2));
        return [Math.cos(a) * q * 0.5, y * 0.5, Math.sin(a) * q * 0.5];
    }, 14, 11, true);
    return apple;
}
/** One turn of binding round the basket's handle. */
function ring(): Shape {
    if (binding === undefined) binding = skin("binding", (u, v) => { const a = u * Math.PI * 2, b = v * Math.PI * 2, q = 0.0108 + Math.cos(b) * 0.0028; return [Math.sin(b) * 0.0038, Math.cos(a) * q, Math.sin(a) * q]; }, 12, 5);
    return binding;
}
function once(turns: number, make: () => s.Part): Shape {
    const out: Shape[] = [];
    s.detail(turns, () => { out.push(shapeOf(make())); });
    return out[0];
}
const steel = hex(0x6d6f73);

export default function bake(): Object3D {
    // Forging hammer, 1.2 kg: square face on the +Z side, cross peen behind. The same measurements are used by art/motion.
    let m = new Model(201);
    for (let i = 0; i < 8; i++) { const y = -0.095 + i * 0.049, w = 0.027 + 0.006 * Math.abs(Math.sin(i * 0.55 - 0.3)); m.beam("timber", 0, y, 0, 0, y + 0.0505, 0, w * 0.8, w, paleOak, 1, 0); }
    m.block("metal", 0, 0.27, 0.006, 0.043, 0.046, 0.066, steel, 0, 0, true);
    m.block("metal", 0, 0.27, 0.046, 0.048, 0.05, 0.018, hex(0x8d9094), 0, 0, true);
    for (let i = 0; i < 4; i++) m.block("metal", 0, 0.27, -0.03 - i * 0.009, 0.043 - i * 0.002, 0.044 - i * 0.0105, 0.0105, steel, 0, 0, true);
    m.block("metal", 0, 0.296, 0.004, 0.018, 0.008, 0.02, hex(0x3a3b3e), 0, 0, true);
    done(m, "hammer");

    // Flat-jawed tongs with the bar they hold: cold at the jaws, yellow at the end under the hammer. The bar is flat (26 by 14 mm), wide side facing +X.
    m = new Model(214);
    const forged = hex(0x34353a);
    for (const e of [-1, 1]) {
        for (let i = 0; i < 6; i++) { const a = -0.13 + i * 0.072, b = a + 0.074, w = (y: number): number => 0.0045 + 0.0085 * Math.sin(Math.max(0, Math.min(1, (0.3 - y) / 0.42)) * 2.2); m.pole("metal", 0, a, e * w(a), 0, b, e * w(b), 0.0095, forged); }
        m.beam("metal", 0, 0.29, -e * 0.004, 0, 0.352, -e * 0.0165, 0.016, 0.0085, forged, 1, 0);
        m.beam("metal", 0, 0.35, -e * 0.0165, 0, 0.412, -e * 0.0155, 0.018, 0.0075, forged, 1, 0);
    }
    m.pole("metal", -0.012, 0.298, 0, 0.012, 0.298, 0, 0.015, forged);
    for (let i = 0; i < 12; i++) { const a = (i / 12) * 6.283, b = ((i + 1.1) / 12) * 6.283; m.pole("metal", Math.cos(a) * 0.0085, -0.052, Math.sin(a) * 0.017, Math.cos(b) * 0.0085, -0.052, Math.sin(b) * 0.017, 0.005, forged); }
    for (let i = 0; i < 9; i++) {
        const y = 0.365 + i * 0.034, h = Math.min(1, Math.max(0, (i - 1.2) / 5));
        m.beam(h > 0.12 ? "glow" : "metal", 0, y, 0, 0, y + 0.035, 0, 0.014, 0.026, h > 0.12 ? { r: 0.18 + 0.82 * h, g: 0.03 + 0.36 * h * h, b: 0.01 + 0.06 * h * h } : hex(0x3a2a24), 0, 1);
    }
    done(m, "tongs");

    // The same with the reins set at 64 degrees to the jaws, which keeps the wrist easy when the bar is turned: cold at the jaws, yellow at the end under the hammer. The bar is flat (26 by 14 mm), wide side facing +X.
    m = new Model(214);
    const twist = 1.117, across2 = Math.sin(twist), along2 = Math.cos(twist);
    for (const e of [-1, 1]) {
        for (let i = 0; i < 6; i++) { const a = -0.045 + i * 0.058, b = a + 0.0595, w = (y: number): number => 0.0045 + 0.0085 * Math.sin(Math.max(0, Math.min(1, (0.3 - y) / 0.42)) * 2.2); m.pole("metal", e * w(a) * across2, a, e * w(a) * along2, e * w(b) * across2, b, e * w(b) * along2, 0.0095, forged); }
        m.beam("metal", 0, 0.29, -e * 0.004, 0, 0.352, -e * 0.0165, 0.016, 0.0085, forged, 1, 0);
        m.beam("metal", 0, 0.35, -e * 0.0165, 0, 0.412, -e * 0.0155, 0.018, 0.0075, forged, 1, 0);
    }
    m.pole("metal", -0.012, 0.298, 0, 0.012, 0.298, 0, 0.015, forged);
    for (let i = 0; i < 12; i++) { const a = (i / 12) * 6.283, b = ((i + 1.1) / 12) * 6.283; const ex = (q: number): number => Math.cos(q) * 0.0085 * along2 + Math.sin(q) * 0.017 * across2, ez = (q: number): number => -Math.cos(q) * 0.0085 * across2 + Math.sin(q) * 0.017 * along2; m.pole("metal", ex(a), -0.022, ez(a), ex(b), -0.022, ez(b), 0.005, forged); }
    for (let i = 0; i < 9; i++) {
        const y = 0.365 + i * 0.034, h = Math.min(1, Math.max(0, (i - 1.2) / 5));
        m.beam(h > 0.12 ? "glow" : "metal", 0, y, 0, 0, y + 0.035, 0, 0.014, 0.026, h > 0.12 ? { r: 0.18 + 0.82 * h, g: 0.03 + 0.36 * h * h, b: 0.01 + 0.06 * h * h } : hex(0x3a2a24), 0, 1);
    }
    done(m, "tongs2");

    // Splitting axe: the edge faces +Z.
    m = new Model(202);
    for (let i = 0; i < 12; i++) { const y = -0.09 + i * 0.071, z = 0.012 * Math.sin(i * 0.5), z2 = 0.012 * Math.sin((i + 1) * 0.5); m.beam("timber", 0, y, z, 0, y + 0.0725, z2, 0.024, 0.036, paleOak, 1, 0); }
    m.block("metal", 0, 0.70, -0.018, 0.034, 0.072, 0.062, steel, 0, 0, true);
    for (let i = 0; i < 6; i++) m.block("metal", 0, 0.70 - i * 0.003, 0.018 + i * 0.0165, 0.031 - i * 0.0052, 0.076 + i * 0.0105, 0.0172, i > 3 ? hex(0xa0a4a8) : steel, 0, 0, true);
    done(m, "axe");

    // Besom: hands go on the smooth pole, twigs at the low end (-Y).
    m = new Model(203);
    for (let i = 0; i < 6; i++) m.pole("timber", 0, -0.62 + i * 0.2, 0.003 * Math.sin(i), 0, -0.42 + i * 0.2, 0.003 * Math.sin(i + 1), 0.027, paleOak);
    for (let i = 0; i < 230; i++) {
        const a = m.rng.next() * 6.283, q = Math.sqrt(m.rng.next()), r0 = 0.012 + 0.026 * q, r1 = 0.03 + 0.085 * q, y1 = -1.02 - 0.09 * m.rng.next() + 0.05 * q;
        m.pole("thatch", Math.cos(a) * r0, -0.56 + 0.03 * m.rng.next(), Math.sin(a) * r0, Math.cos(a) * r1 * 1.35, y1, Math.sin(a) * r1 * 0.7, 0.0055, hex(0x6b5433));
    }
    for (const y of [-0.6, -0.655, -0.71]) m.place("cloth", disc[0], 0, y, 0, 0.088 + (-0.6 - y) * 0.16, 0.013, 0.088 + (-0.6 - y) * 0.13, linen);
    done(m, "broom");

    // Draw hoe: held thumbs up, so the blade is at the low end (-Y), its edge towards +Z.
    m = new Model(204);
    for (let i = 0; i < 8; i++) m.pole("timber", 0, -1.0 + i * 0.18, 0.003 * Math.sin(i * 1.3), 0, -0.82 + i * 0.18, 0.003 * Math.sin((i + 1) * 1.3), 0.03, paleOak);
    m.pole("metal", 0, -1.04, 0, 0, -0.95, 0, 0.038, steel);
    m.beam("metal", 0, -1.03, 0, 0, -1.05, 0.07, 0.014, 0.014, steel, 1, 0);
    for (let i = 0; i < 5; i++) m.beam("metal", 0, -1.045 - i * 0.004, 0.06 + i * 0.026, 0, -1.049 - i * 0.004, 0.087 + i * 0.026, 0.13 + i * 0.008, 0.006 - i * 0.0007, i > 3 ? hex(0xa0a4a8) : steel, 0, 0, 1);
    done(m, "hoe");

    // Scythe, to the measure of the one in the film the mowing was read from (art/motion/jobs_real.py): the origin is the right hand's grip. The snath runs up
    // to the left hand, which holds the wood itself (+Y), and 1.10 m down to the blade, which reaches to the mower's left (+X), lies flat when the snath leans 47 degrees and
    // curves back towards the mower, with the edge on that side.
    m = new Model(205);
    const lean = (47 * Math.PI) / 180, off = [0, -Math.sin(lean), Math.cos(lean)], snath = (y: number): number[] => [0, y, -0.038 - 0.022 * Math.sin((y + 1.1) * 1.83)], heel = snath(-1.1);
    for (let i = 0; i < 17; i++) { const a = snath(-1.1 + i * 0.1), b = snath(-0.995 + i * 0.1); m.pole("timber", a[0], a[1], a[2], b[0], b[1], b[2], 0.034, paleOak); }
    for (const y of [0]) { const q = snath(y); m.pole("timber", q[0], q[1] - 0.012, q[2], 0, y - 0.004, -0.02, 0.022, oak); m.pole("timber", 0, y - 0.058, 0, 0, y + 0.058, 0, 0.028, oak); }
    const bow = (t: number): number => 0.03 + 0.07 * t - 0.2 * t * t, cut = (t: number, more: number): number[] => { const e = bow(t) + more; return [t * 0.78, heel[1] + off[1] * e, heel[2] + off[2] * e]; };
    for (let i = 0; i < 16; i++) {
        const a = i / 16, b = (i + 1.06) / 16, p = cut(a, 0), q = cut(b, 0), u = cut(a, 0.034 * (1 - a * 0.8)), v = cut(b, 0.034 * (1 - b * 0.8));
        m.beam("metal", p[0], p[1], p[2], q[0], q[1], q[2], 0.07 * (1 - Math.pow(a, 2.4) * 0.86), 0.0035, i % 16 < 1 ? steel : hex(0x9a9ea2), 0, off[1] * -1, off[2]);
        m.beam("metal", u[0], u[1], u[2], v[0], v[1], v[2], 0.008, 0.009, steel, 0, off[1] * -1, off[2]);
    }
    m.pole("metal", 0, -1.09, heel[2], 0.07, cut(0.09, 0)[1], cut(0.09, 0)[2], 0.014, steel);
    m.pole("metal", 0, -1.105, heel[2], 0, -1.04, heel[2] - 0.001, 0.041, steel);
    done(m, "scythe");

    m = new Model(206);
    // Its bend stays under the brim of the shepherd's hat; 18 cm longer it stood through the straw.
    const bend = 0.44;
    m.pole("timber", 0, -1.02, 0, 0, bend, 0, 0.032, paleOak);
    for (let i = 0; i < 9; i++) {
        const a = Math.PI * (1 - i / 9 * 1.3), b = Math.PI * (1 - (i + 1) / 9 * 1.3);
        m.pole("timber", 0, bend + Math.sin(a) * 0.1, 0.1 + Math.cos(a) * 0.1, 0, bend + Math.sin(b) * 0.1, 0.1 + Math.cos(b) * 0.1, 0.03, paleOak);
    }
    done(m, "crook");

    m = new Model(207);
    // It ends a hand's breadth behind the rear hand: longer, it lay in the belly of whoever sits and fishes.
    for (let i = 0; i < 6; i++) m.pole("timber", 0, i === 0 ? -0.09 : -0.25 + i * 0.46, 0.004 * i * i, 0, -0.25 + (i + 1.02) * 0.46, 0.004 * (i + 1) ** 2, 0.03 - i * 0.004, hex(0x9a7a4a));
    done(m, "rod");

    // A sack of grain, half filled so that it folds over a shoulder: the origin is where it rests, +Z the way its tied neck hangs in front.
    m = new Model(208);
    m.place("sack", skin("sack", (u, v) => {
        const a = u * Math.PI * 2, z = -0.36 + v * 0.74, neck = Math.max(0, (v - 0.9) / 0.1), body = Math.pow(Math.sin(Math.PI * Math.min(1, 0.045 + v * 0.93)), 0.42);
        const r = neck > 0 ? 0.045 + 0.075 * Math.pow(1 - neck, 2) + 0.03 * Math.max(0, neck - 0.55) : body, k = neck > 0 ? 1 : 0.158 + 0.012 * Math.sin(v * 9 + a);
        const fold = 1 + 0.045 * Math.sin(a * 5 + z * 9) + 0.035 * Math.sin(a * 3 - z * 23 + 1.7) + 0.05 * Math.sin(a + z * 6) + 0.05 * neck * Math.sin(a * 9), sag = -0.95 * z * z, wide = Math.cos(a) * r * k * 1.16 * fold, tall = Math.sin(a) * r * k * (Math.sin(a) < 0 ? 0.72 : 0.92) * fold;
        return [wide, 0.1 + sag + tall, z];
    }, 26, 30), 0, 0, 0, 1, 1, 1, linen);
    for (let i = 0; i < 9; i++) { const a = (i / 9) * 6.283, b = ((i + 1.1) / 9) * 6.283; m.pole("thatch", Math.cos(a) * 0.05, -0.005 + Math.sin(a) * 0.046, 0.315, Math.cos(b) * 0.05, -0.005 + Math.sin(b) * 0.046, 0.315, 0.011, hex(0x6b5433)); }
    done(m, "sack");

    // Market basket hung from its handle: the origin is the top of the handle, the basket hangs down (-Y). It weighs 3 kg with apples.
    m = new Model(209);
    const willow = hex(0x8a6a3e), willowDark = hex(0x6d5230), willowPale = hex(0xa4834f), rimAt = (y: number): number => 0.118 + 0.05 * Math.pow(Math.max(0, Math.min(1, (y + 0.4) / 0.19)), 0.7);
    // Weavers go in and out round 22 stakes, the other way on every second row.
    const weaver = (y: number, r: number, turn: number, thick: number): Shape => skin("weaver", (u, v) => {
        const a = u * Math.PI * 2, b = v * Math.PI * 2, wave = Math.cos(a * 11 + turn) * 0.0035, q = r + wave + Math.cos(b) * thick;
        return [Math.cos(a) * q, y + Math.sin(b) * thick * 1.15, Math.sin(a) * q];
    }, 66, 5, true);
    for (let i = 0; i < 17; i++) { const y = -0.394 + i * 0.0108; m.place("thatch", weaver(y, rimAt(y), i % 2 === 0 ? 0 : Math.PI, 0.0052), 0, 0, 0, 1, 1, 1, i % 5 === 3 ? willowDark : i % 3 === 1 ? willowPale : willow); }
    for (let i = 0; i < 22; i++) {
        const a = (i / 22) * Math.PI * 2;
        for (let k = 0; k < 4; k++) { const y0 = -0.398 + k * 0.047, y1 = y0 + 0.049; m.pole("thatch", Math.cos(a) * rimAt(y0), y0, Math.sin(a) * rimAt(y0), Math.cos(a) * rimAt(y1), y1, Math.sin(a) * rimAt(y1), 0.007, willowDark); }
    }
    // Foot and plaited rim.
    m.place("thatch", weaver(-0.399, rimAt(-0.4) + 0.003, 0, 0.007), 0, 0, 0, 1, 1, 1, willowDark);
    for (const e of [0, 1]) m.place("thatch", skin("plait", (u, v) => {
        const a = u * Math.PI * 2, b = v * Math.PI * 2, w = a * 16 + e * Math.PI, q = 0.169 + Math.cos(w) * 0.0055 + Math.cos(b) * 0.0062;
        return [Math.cos(a) * q, -0.207 + Math.sin(w) * 0.0055 + Math.sin(b) * 0.0062, Math.sin(a) * q];
    }, 128, 5, true), 0, 0, 0, 1, 1, 1, e === 0 ? willow : willowPale);
    m.place("thatch", disc[0], 0, -0.398, 0, 0.236, 0.008, 0.236, willowDark);
    // Handle: three rods twisted together, bound where the hand goes.
    for (let e = 0; e < 3; e++) m.place("thatch", skin("bail", (u, v) => {
        const a = u * Math.PI, b = v * Math.PI * 2, w = u * 22 + (e / 3) * Math.PI * 2, q = 1 + (Math.cos(w) * 0.0045 + Math.cos(b) * 0.0046) / 0.17, z = Math.sin(w) * 0.0045 + Math.sin(b) * 0.0046;
        return [Math.cos(a) * 0.166 * q, -0.262 + Math.sin(a) * 0.253 * q - (Math.abs(Math.cos(a)) > 0.98 ? 0.02 : 0), z];
    }, 60, 5), 0, 0, 0, 1, 1, 1, e === 1 ? willowPale : willow);
    for (let i = 0; i < 15; i++) { const x = (i - 7) * 0.0068, y = -0.262 + Math.sqrt(Math.max(0, 1 - (x / 0.166) * (x / 0.166))) * 0.253; m.place("thatch", ring(), x, y, 0, 1, 1, 1, i % 4 === 1 ? willowPale : willowDark); }
    for (let i = 0; i < 21; i++) {
        // Apples: a full layer, then a few on top.
        const top = i > 14, a = i * 2.4, q = top ? 0.02 + 0.052 * Math.sqrt((i - 14) / 6) : 0.128 * Math.sqrt((i + 0.6) / 15.6), d = 0.061 + 0.009 * m.rng.next();
        m.aim("leafy", appleShape(), Math.cos(a) * q, -0.268 + (top ? 0.046 : 0.0) + 0.006 * m.rng.next(), Math.sin(a) * q, m.rng.spread(0.7), 1, m.rng.spread(0.7), 0, 0.1, 1, d, d, d, m.rng.next() > 0.72 ? hex(0xb8a03a) : m.rng.next() > 0.5 ? hex(0x9c2a20) : hex(0xb04a2c));
    }
    done(m, "basket");

    // A single apple, 6.6 cm across: the origin is its middle, the stalk points up (+Y).
    m = new Model(219);
    m.aim("leafy", appleShape(), 0, 0, 0, 0, 1, 0, 0, 0, 1, 0.066, 0.066, 0.066, hex(0x9c2a20));
    m.pole("timber", 0, 0.018, 0, 0.004, 0.036, 0.001, 0.0028, darkOak);
    done(m, "apple");

    m = new Model(210);
    basket(m, 0, 0, 0, 0.42, 0.22, "bread");
    done(m, "loaves");

    // Turned wooden beer mug: the origin is its middle, +Y is up.
    m = new Model(211);
    m.place("board", once(20, () => s.shell(s.loft("mug", [s.station(0, 1, 1), s.station(0.1, 1.03, 1.03), s.station(0.5, 0.93, 0.93), s.station(1, 0.98, 0.98)]), 0.09, "top")), 0, -0.062, 0, 0.078, 0.124, 0.078, oak);
    for (const y of [-0.036, 0.034]) m.place("timber", disc[0], 0, y, 0, 0.081, 0.009, 0.081, darkOak);
    m.place("clay", disc[0], 0, 0.036, 0, 0.069, 0.006, 0.069, hex(0x8a5a22));
    m.place("cloth", disc[0], 0, 0.042, 0, 0.068, 0.008, 0.068, hex(0xe8dcc0));
    done(m, "mug");

    // Gittern, a small medieval lute for a boy. Origin on the soundboard over the bridge side of the rose; +Y to the pegs, +Z out of the soundboard, away from the player.
    m = new Model(212);
    // Half-width of the pear at t: 0 where the neck joins, 1 at the tail. The widest place is two thirds down.
    const pear = (t: number): number => 0.104 * Math.pow(Math.sin(Math.PI * Math.min(1, 0.024 + 0.976 * Math.pow(t, 1.65))), 0.56), down = (u: number): number => Math.sin((u * Math.PI) / 2);
    for (let r = 0; r < 9; r++) m.place("board", skin("rib", (u, v) => {
        // Nine ribs, bent from the neck to the tail, each a little flat across.
        const t = down(v), ph = ((r + 1 - u) / 9) * Math.PI, w = pear(t) * (1 - 0.012 * Math.sin(u * Math.PI));
        return [Math.cos(ph) * w, 0.155 - t * 0.285, -Math.sin(ph) * w * 0.94];
    }, 4, 26), 0, 0, 0, 1, 1, 1, r % 2 === 0 ? hex(0x6e4020) : hex(0x93622f));
    m.place("board", skin("top", (u, v) => { const t = down(v); return [(u - 0.5) * 2 * pear(t) * 1.012, 0.155 - t * 0.286, 0.002]; }, 8, 30, true), 0, 0, 0, 1, 1, 1, hex(0xd8b67c));
    for (let i = 0; i < 40; i++) for (const e of [-1, 1]) { const a = down(i / 40), b = down((i + 1) / 40); m.pole("board", e * pear(a), 0.155 - a * 0.286, 0.0015, e * pear(b), 0.155 - b * 0.286, 0.0015, 0.005, hex(0x5a3218)); }
    m.aim("metal", disc[0], 0, 0.03, 0.0032, 0, 0, 1, 0, 1, 0, 0.052, 0.0015, 0.052, { r: 0.035, g: 0.022, b: 0.012 });
    for (let i = 0; i < 12; i++) { const a = (i / 12) * 6.283; m.pole("board", 0, 0.03, 0.0048, Math.cos(a) * 0.026, 0.03 + Math.sin(a) * 0.026, 0.0048, 0.0022, hex(0xb08a50)); }
    m.block("timber", 0, -0.072, 0.0055, 0.07, 0.009, 0.007, darkOak, 0, 0, true);
    m.place("timber", skin("neck", (u, v) => {
        // Flat in front for the fingers, round behind for the palm.
        const a = u * Math.PI * 2, w = 0.0195 - 0.003 * v, z = Math.sin(a);
        return [Math.cos(a) * w, 0.143 + v * 0.232, z > 0 ? 0.003 * Math.min(1, z * 4) : z * (0.021 - 0.003 * v)];
    }, 20, 4), 0, 0, 0, 1, 1, 1, darkOak);
    for (let i = 0; i < 7; i++) m.beam("cloth", -0.018, 0.17 + i * 0.027, 0.0052, 0.018, 0.17 + i * 0.027, 0.0052, 0.0022, 0.0022, linen, 0, 0, 1);
    m.beam("timber", 0, 0.372, -0.004, 0, 0.43, -0.052, 0.034, 0.018, darkOak, 0, 0, 1);
    for (let i = 0; i < 4; i++) { const e = i % 2 === 1 ? 1 : -1, y = 0.385 + i * 0.011, z = -0.016 - i * 0.0095; m.pole("timber", e * 0.012, y, z, e * 0.038, y + 0.003, z, 0.006, oak); }
    for (let i = 0; i < 4; i++) m.pole("cloth", (i - 1.5) * 0.0085, -0.072, 0.0095, (i - 1.5) * 0.0062, 0.372, 0.0075, 0.0011, hex(0xe9dfbe));
    done(m, "lute");

    m = new Model(213);
    m.beam("timber", -0.62, 0, 0, 0.62, 0, 0, 0.07, 0.06, paleOak);
    for (const e of [-1, 1]) m.pole("cloth", e * 0.58, 0, 0, e * 0.58, -0.55, 0, 0.012, linen);
    done(m, "yoke");

    m = new Model(214);
    m.block("cloth", 0, 0, 0.05, 0.3, 0.06, 0.36, hex(0xe0d6bd), 0.2, 0.1, true);
    m.block("cloth", 0.03, 0.05, 0.02, 0.24, 0.05, 0.26, hex(0xd8ccb0), -0.4, -0.1, true);
    done(m, "linen");

    m = new Model(215);
    m.block("clay", 0, 0, 0.03, 0.22, 0.045, 0.16, hex(0xb57f42), 0, 0, true);
    m.place("timber", disc[0], 0.2, -0.02, 0.03, 0.1, 0.02, 0.1, greyOak);
    done(m, "bread");
    // A round of firewood as thin as one hand can take it from above, 0.31 tall: the origin is its middle, +Y the grain.
    m = new Model(222);
    m.pole("timber", 0, -0.152, 0, 0, 0.152, 0, 0.096, hex(0x5a4632));
    for (const e of [-1, 1]) m.place("board", disc[0], 0, e * 0.152 - (e > 0 ? 0 : 0.003), 0, 0.090, 0.003, 0.090, hex(0xc9a877));
    done(m, "log");

    // A weed with its root and a clod of earth: the origin is where it comes out of the ground.
    m = new Model(235);
    for (let i = 0; i < 11; i++) {
        const a = i * 2.4 + m.rng.spread(0.3), up = 0.55 + 0.9 * (i / 11), x = Math.cos(a), z = Math.sin(a), len = m.rng.range(0.085, 0.14);
        m.aim("leafy", leaf, x * 0.004, 0.004, z * 0.004, x * up, 1, z * up, -x, up, -z, 0.034, len, 0.03, hex(i % 3 === 0 ? 0x66803a : 0x4f6b2c));
    }
    for (let i = 0; i < 7; i++) { const a = i * 2.4, q = 0.012 + 0.016 * m.rng.next(); m.pole("timber", 0, 0.004, 0, Math.cos(a) * q, -0.045 - 0.035 * m.rng.next(), Math.sin(a) * q, 0.0032, hex(0xb7a582)); }
    m.block("clay", 0, -0.022, 0, 0.036, 0.034, 0.036, hex(0x3b2a1c), 0.3, 0.2);
    done(m, "weed");

    // Goose quill cut as a plectrum: held at the origin, its tip 0.03 below (-Y), the feather above.
    m = new Model(225);
    // Cut off behind the fingers: a whole feather would stick out through the back of a small hand.
    m.pole("cloth", 0, -0.03, 0, 0, 0.014, 0, 0.0034, hex(0xe6dcc0));
    done(m, "quill");

    // Crank handle: the origin is the middle of the grip, which runs along X; the axle lies 0.28 below it (-Y).
    m = new Model(223);
    m.pole("timber", -0.15, 0, 0, 0.15, 0, 0, 0.034, paleOak);
    m.beam("metal", -0.155, 0.01, 0, -0.155, -0.30, 0, 0.042, 0.03, iron, 1, 0);
    m.pole("metal", -0.42, -0.28, 0, -0.14, -0.28, 0, 0.05, iron);
    done(m, "crank");

    // Pull for the bellows: a wooden toggle along X on a rope that goes up.
    m = new Model(224);
    m.pole("timber", -0.11, 0, 0, 0.11, 0, 0, 0.03, paleOak);
    m.pole("thatch", 0, 0, 0, 0, 0.75, 0, 0.016, hex(0x8a744c));
    m.place("thatch", bead[0], 0, 0.02, 0, 0.034, 0.04, 0.034, hex(0x7a6440));
    done(m, "pull");
    // A cut log to sit on, 0.34 high.
    m = new Model(226);
    m.place("timber", disc[0], 0, 0, 0, 0.35, 0.325, 0.35, hex(0x5a4632));
    m.place("board", disc[0], 0, 0.322, 0, 0.325, 0.018, 0.325, hex(0xb8996c));
    done(m, "stool");

    // Flat stone at the water's edge for rubbing linen on.
    m = new Model(227);
    m.block("stone", 0, 0.03, 0, 0.56, 0.145, 0.46, hex(0x9a9484), 0.06, 0);
    done(m, "washstone");
    // A short hand broom: birch twigs bound three times. The grip is the origin, the twigs fan out from the thumb side of the fist (+Y), broad along X. It is worn aslant (longer on +X),
    // as brooms are that always meet the ground at the same slope: held 48 degrees steep with +X up, its whole edge lies on the ground (BESOM in art/motion/jobs_real.py).
    m = new Model(231);
    for (let i = 0; i < 26; i++) {
        const a = i * 2.4, q = 0.0155 * Math.sqrt((i + 0.5) / 26), x = Math.cos(a) * q, z = Math.sin(a) * q;
        m.pole("timber", x, -0.11 - 0.02 * m.rng.next(), z, x, 0.15, z, 0.0075, hex(0x5b4030));
    }
    for (const y of [-0.09, 0.075, 0.12]) for (let i = 0; i < 4; i++) m.place("thatch", disc[0], 0, y + i * 0.0065, 0, 0.0385, 0.0062, 0.0385, hex(0x9a8050));
    for (let i = 0; i < 230; i++) {
        const a = i * 2.4, k = Math.sqrt((i + 0.5) / 230), x = Math.cos(a) * k, z = Math.sin(a) * k, w = m.rng.spread(0.010), out = x * 0.066 + w * 2, len = 0.52 + 0.9 * out - m.rng.range(0, 0.035);
        const p1 = [x * 0.034 + w, 0.26, z * 0.023], p2 = [out, len, z * 0.036 + m.rng.spread(0.009)];
        m.pole("timber", x * 0.0155, 0.12, z * 0.0155, p1[0], p1[1], p1[2], 0.0044, hex(i % 3 === 0 ? 0x6b4a34 : 0x4a3426));
        m.pole("timber", p1[0], p1[1], p1[2], p2[0], p2[1], p2[2], 0.0028, hex(i % 4 === 0 ? 0x7a5a3e : 0x563c2b));
    }
    done(m, "besom");

    // Wet linen in the washerwoman's hands: one cloth gathered in both fists. The origin lies between the fists, which are at x = -0.047 and 0.047; the cloth passes through them,
    // sags between them, falls over at the outer ends and hangs down in folds that run together.
    m = new Model(233);
    {
        const F = 0.047, wave = (a: number, v: number): number => 0.40 * Math.sin(a * 5 + v * 2.6) + 0.26 * Math.sin(a * 9 - v * 4 + 1) + 0.14 * Math.sin(a * 15 + v * 8);
        const at = (u: number, v: number): [number, number, number] => {
            const a = u * Math.PI * 2, fold = wave(a, v), half = 0.070 + 0.034 * smooth(0.1, 0.9, v), x = Math.cos(a) * half * (1 + 0.10 * fold * smooth(0.12, 0.5, v)), k = Math.abs(x) / F;
            const top = k < 1 ? 0.020 - 0.072 * Math.pow(1 - k * k, 0.8) : 0.020 - 0.075 * Math.pow(Math.min(1, (k - 1) / 0.5), 1.4), low = -0.335 + 0.022 * Math.sin(a * 3 + 0.6) + 0.014 * fold;
            const pinch = Math.exp(-Math.pow((k - 1) / 0.32, 2)) * (1 - smooth(0.06, 0.34, v)), thick = (0.016 + 0.052 * smooth(0.02, 0.5, v)) * (1 - 0.25 * pinch), close = smooth(-0.01, 0.045, v) * (1 - 0.82 * smooth(0.95, 1, v));
            return [x, top + (low - top) * v, Math.sin(a) * thick * (1 + (0.18 + 0.62 * smooth(0.08, 0.5, v)) * fold) * close + 0.012 * Math.sin(x * 38 + v * 3) * smooth(0.1, 0.7, v)];
        };
        m.place("cloth", skin("wetlinen", at, 96, 40), 0, 0, 0, 1, 1, 1, hex(0xc6bda6));
    }
    done(m, "wetlinen");

    // The washtub: half a cask with two staves left long as ears, water in it, and linen soaking.
    m = new Model(234);
    {
        const n = 19, R0 = 0.232, R1 = 0.262, H = 0.34, wood = [hex(0x8a6c48), hex(0x9a7a52), hex(0x7b5f40)];
        for (let i = 0; i < n; i++) {
            const a = (i / n) * Math.PI * 2, b = ((i + 0.985) / n) * Math.PI * 2, mid = (a + b) / 2, tall = i === 0 || i === 9 ? H + 0.11 : H + m.rng.spread(0.006), w = 2 * R1 * Math.sin((b - a) / 2) * 1.02;
            m.beam("board", Math.cos(mid) * R0, 0, Math.sin(mid) * R0, Math.cos(mid) * R1, tall, Math.sin(mid) * R1, w, 0.022, wood[i % 3], Math.cos(mid), Math.sin(mid));
        }
        for (const y of [0.07, 0.25]) for (let i = 0; i < 30; i++) { const a = (i / 30) * Math.PI * 2, b = ((i + 1.03) / 30) * Math.PI * 2, q = R0 + (R1 - R0) * (y / H) + 0.0135; m.beam("timber", Math.cos(a) * q, y, Math.sin(a) * q, Math.cos(b) * q, y, Math.sin(b) * q, 0.03, 0.006, hex(0x6a5236), Math.cos((a + b) / 2), Math.sin((a + b) / 2)); }
        m.place("board", disc[0], 0, 0.02, 0, 0.464, 0.02, 0.464, wood[2]);
        m.place("pool", disc[0], 0, 0.262, 0, 0.488, 0.012, 0.488, { r: 0.034, g: 0.036, b: 0.024 });
        // Linen half under the water.
        const heap = (u: number, v: number): [number, number, number] => { const q = u * Math.PI * 2, rr = 0.115 * v * (1 + 0.16 * Math.sin(q * 3 + 1) + 0.10 * Math.sin(q * 5 + 2)), fold = 0.55 * Math.sin(q * 4 + v * 5) + 0.45 * Math.sin(q * 7 - v * 8 + 1), h = Math.pow(Math.max(0, 1 - v * v), 0.7); return [Math.cos(q) * rr * 1.2 - 0.075, 0.262 + 0.040 * h * (1 + 0.45 * fold) - 0.022 * smooth(0.75, 1, v), Math.sin(q) * rr - 0.03]; };
        m.place("cloth", skin("soak", heap, 56, 16), 0, 0, 0, 1, 1, 1, hex(0xb9b19c));
    }
    done(m, "washtub");

    for (const k of ["apples", "pears"]) {
        // The stall's tubs, for trying out movements away from the market.
        m = new Model(k === "apples" ? 220 : 221);
        basket(m, 0, 0, 0, 0.5, 0.24, k === "apples" ? "apples" : "pears");
        done(m, k === "apples" ? "tubApples" : "tubPears");
    }
    return root;
}

// One small story per yard: what somebody was doing here a moment ago. World coordinates.
import { Object3D, Vector3 } from "three";
import { groundHeight } from "../src/world/height";
import { fields, JETTY, site } from "../src/world/layout";
import { ball, disc, hex, leaf, Model, vary } from "./lib/kit";
import { darkOak, greyOak, iron, oak, paleOak, strawNew, tuft } from "./lib/house";
import { ashlar, times } from "./lib/build";
import { cream, linen } from "./lib/props";

export default function bake(): Object3D {
    const m = new Model(181), g = groundHeight, r = m.rng, bark = hex(0x5a4632), fresh = hex(0xd2b384), rope = hex(0x8a744c), silver = hex(0x9aa0a0), reed = hex(0xb39a5c);
    const at = (x: number, z: number, turn: number): void => m.frame(x, g(x, z), z, turn);

    // By the jetty: split fish drying on a rack, eel traps waiting for the night.
    at(-12.2, 26.4, 0.5);
    for (const e of [-1.2, 1.2]) { m.pole("timber", e, -0.2, -0.32, e, 1.62, 0.05, 0.06, greyOak); m.pole("timber", e, -0.2, 0.32, e, 1.62, -0.05, 0.06, greyOak); }
    for (const y of [1.5, 1.05]) m.pole("timber", -1.45, y, 0, 1.45, y + 0.02, 0, 0.045, greyOak);
    for (let k = 0; k < 2; k++) for (let i = 0; i < 13; i++) {
        const x = -1.12 + i * 0.187 + r.spread(0.02), y = (k === 0 ? 1.5 : 1.05) - 0.02, l = r.range(0.24, 0.33), t = r.chance(0.3) ? hex(0x8d8a78) : silver;
        for (const e of [-1, 1]) m.aim("clay", leaf, x, y, 0.015 * e, 0, -1, 0.06 * e, 0, 0, e, 0.10, l, 0.4, t);
        m.pole("cloth", x, y + 0.025, 0, x, y - 0.03, 0, 0.008, rope);
    }
    for (let q = 0; q < 3; q++) {
        const x = 2.4 + q * 0.5, z = 0.5 - q * 0.34;
        for (let i = 0; i < 9; i++) { const v = i / 9, w = 0.17 - 0.09 * v; m.aim("thatch", disc[0], x + v * 0.75, 0.16 + v * 0.02, z + v * 0.12, 0.75, 0.02, 0.12, 0, 1, 0, w * 2, 0.022, w * 2, hex(0x7a5f38)); }
        for (let i = 0; i < 12; i++) { const a = (i / 12) * 6.283; m.pole("thatch", x, 0.16 + Math.sin(a) * 0.17, z + Math.cos(a) * 0.17, x + 0.82, 0.18 + Math.sin(a) * 0.075, z + 0.13 + Math.cos(a) * 0.075, 0.011, hex(0x94794a)); }
    }

    // The mill yard: a shaving horse with a shingle in its jaws, a trestle with a log half sawn through.
    at(-32.4, 5.6, 0.9);
    m.beam("timber", -0.95, 0.5, 0, 0.95, 0.42, 0, 0.24, 0.12, oak);
    for (const [x, z] of [[-0.8, 0.2], [-0.8, -0.2], [0.75, 0]] as number[][]) m.pole("timber", x, 0.44, z * 0.5, x + (x < 0 ? -0.12 : 0.12), -0.06, z * 1.5, 0.065, oak);
    m.beam("timber", 0.2, 0.42, 0, 0.42, 0.86, 0, 0.09, 0.07, paleOak);
    m.block("timber", 0.45, 0.9, 0, 0.13, 0.12, 0.24, paleOak, 0, 0.3, true);
    m.beam("board", -0.05, 0.74, 0, 0.75, 0.82, 0, 0.13, 0.018, fresh, 0, 0, 1);
    m.beam("metal", -0.02, 0.82, -0.2, -0.02, 0.82, 0.2, 0.045, 0.008, hex(0x9a9ea2), 0, 0, 1);
    for (const e of [-0.24, 0.24]) m.pole("timber", -0.02, 0.82, e * 0.85, -0.13, 0.8, e, 0.028, oak);
    for (let i = 0; i < 70; i++) m.aim("board", leaf, r.spread(0.9) - 0.1, 0.03 + r.next() * 0.02, r.spread(0.8), r.spread(1), 0.25, r.spread(1), 0, 1, 0, 0.035, r.range(0.08, 0.2), 0.8, fresh);
    for (let k = 0; k < 8; k++) for (let i = 0; i < 4; i++) m.block("shingle", 1.5 + (k % 2) * 0.05, 0.03 + k * 0.045, -0.36 + i * 0.13, 0.42, 0.028, 0.12, hex(0xb08d5c), r.spread(0.05), 0, true);
    at(-33.6, 2.4, -0.3);
    for (const x of [-0.7, 0.7]) for (const e of [-1, 1]) m.pole("timber", x, -0.05, e * 0.42, x, 1.05, -e * 0.3, 0.085, oak);
    m.pole("timber", -1.4, 0.82, 0, 1.55, 0.84, 0, 0.27, bark);
    for (const e of [-1.41, 1.56]) m.aim("board", disc[0], e, 0.83, 0, 1, 0, 0, 0, 1, 0, 0.255, 0.012, 0.255, fresh);
    m.block("metal", 0.12, 0.93, 0, 0.006, 0.15, 1.25, hex(0x8a8e92), 0, 0, true);
    for (const e of [-0.66, 0.66]) m.pole("timber", 0.12, 0.92, e, 0.12, 1.2, e, 0.032, paleOak);
    for (let i = 0; i < 3; i++) m.aim("clay", ball[0], 0.12 + r.spread(0.1), 0.02, r.spread(0.12), 0, 1, 0, 0, 0, 1, 0.34 - i * 0.07, 0.07, 0.3 - i * 0.05, hex(0xcaa771));

    // Behind the smithy: a grindstone in its trough and a scythe blade waiting for an edge.
    const sm = site("smithy"), sc = Math.cos(sm.ry), sn = Math.sin(sm.ry), gx = sm.x + 4.9 * sc + 2.6 * sn, gz = sm.z - 4.9 * sn + 2.6 * sc;
    at(gx, gz, sm.ry + 0.4);
    for (const e of [-0.2, 0.2]) { m.beam("timber", -0.6, 0.62, e, 0.6, 0.62, e, 0.09, 0.09, darkOak); for (const x of [-0.52, 0.52]) m.beam("timber", x, -0.1, e, x, 0.6, e, 0.09, 0.09, darkOak); }
    m.aim("stone", disc[0], 0, 0.66, -0.055, 0, 0, 1, 0, 1, 0, 0.72, 0.11, 0.72, hex(0xa8a294));
    m.pole("metal", 0, 0.66, -0.3, 0, 0.66, 0.38, 0.035, iron);
    m.beam("metal", 0, 0.66, 0.36, 0.2, 0.52, 0.36, 0.03, 0.02, iron);
    m.pole("timber", 0.2, 0.52, 0.36, 0.2, 0.52, 0.5, 0.035, paleOak);
    m.block("timber", 0, 0.24, 0, 0.78, 0.2, 0.26, greyOak, 0, 0, true);
    m.place("metal", disc[0], 0, 0.335, 0, 0.7, 0.01, 0.2, { r: 0.04, g: 0.055, b: 0.055 });

    // Beside the barn: the dung heap with its fork, a barrow left where the work stopped.
    at(50.8, 5.4, 0.2);
    const muck = [hex(0x3a2d1c), hex(0x4a3a22), hex(0x5a4828)];
    m.aim("clay", ball[0], 0, 0.0, 0, 0, 1, 0, 0, 0, 1, 2.3, 0.95, 1.8, muck[0]);
    for (let i = 0; i < 420; i++) { const a = r.next() * 6.283, q = Math.sqrt(r.next()), h = 0.47 * Math.sqrt(Math.max(0, 1 - q * q)), d = r.range(0.05, 0.13); m.block("clay", Math.cos(a) * q * 1.22, h + 0.01, Math.sin(a) * q * 0.96, d * 1.5, d * 0.7, d, vary(muck[r.int(3)], r, 0.35), r.next() * 6, r.spread(0.6)); }
    for (let i = 0; i < 34; i++) { const a = r.next() * 6.283, q = Math.sqrt(r.next()) * 0.95; straw(m, Math.cos(a) * q * 1.2, 0.47 * Math.sqrt(1 - q * q) + 0.02, Math.sin(a) * q * 0.95, 0.4, 0.05, 0.4, 5, r.chance(0.5) ? strawNew : hex(0x8a7238)); }
    m.pole("timber", 0.25, 0.55, 0.1, 0.75, 1.95, 0.35, 0.034, paleOak);
    for (const e of [-0.09, 0, 0.09]) m.pole("metal", 0.25 + e, 0.56, 0.1 - e * 0.4, 0.13 + e, 0.2, 0.04 - e * 0.4, 0.014, iron);
    at(48.4, 7.9, 2.0);
    for (const e of [-1, 1]) { m.beam("timber", -0.95, 0.34, e * 0.2, 0.95, 0.52, e * 0.31, 0.06, 0.05, oak); m.beam("timber", 0.3, 0.44, e * 0.27, 0.36, 0, e * 0.31, 0.05, 0.05, oak); m.beam("board", -0.5, 0.52, e * 0.27, 0.5, 0.6, e * 0.31, 0.24, 0.03, greyOak, 0, e); }
    m.beam("board", -0.5, 0.4, 0, 0.5, 0.48, 0, 0.5, 0.03, greyOak, 0, 0, 1);
    m.aim("timber", disc[0], -0.95, 0.27, -0.035, 0, 0, 1, 0, 1, 0, 0.5, 0.07, 0.5, oak);
    m.aim("metal", disc[0], -0.95, 0.27, -0.025, 0, 0, 1, 0, 1, 0, 0.53, 0.05, 0.53, iron);
    m.aim("clay", ball[0], 0, 0.6, 0, 0, 1, 0, 0, 0, 1, 0.85, 0.3, 0.5, hex(0x3f301d));

    // Garden of house F: a wattle fence half woven, the rods in a bundle and the billhook in the last stake.
    at(25.0, -49.6, -0.35);
    for (let i = 0; i < 9; i++) m.pole("timber", i * 0.42, -0.25, 0, i * 0.42 + r.spread(0.03), 1.05 + r.spread(0.05), r.spread(0.03), 0.045, bark);
    for (let k = 0; k < 12; k++) for (let i = 0; i < (k < 5 ? 8 : k < 9 ? 5 : 3); i++) { const e = (i + k) % 2 === 0 ? 0.035 : -0.035; m.pole("timber", i * 0.42, 0.06 + k * 0.072, e, (i + 1) * 0.42, 0.06 + k * 0.072 + r.spread(0.01), -e, 0.026, r.chance(0.4) ? hex(0x7a5a38) : hex(0x5f4a30)); }
    for (let i = 0; i < 26; i++) { const a = r.next() * 6.28, q = 0.13 * Math.sqrt(r.next()); m.pole("timber", 1.6 + r.spread(0.1), 0.13 + Math.sin(a) * q, 0.9 + Math.cos(a) * q, 3.9 + r.spread(0.2), 0.12 + Math.sin(a) * q * 1.2, 0.75 + Math.cos(a) * q * 1.4, 0.018, hex(0x6b5233)); }
    for (const x of [2.1, 3.2]) m.aim("thatch", disc[0], x, 0.13, 0.86, 1, 0, -0.07, 0, 1, 0, 0.29, 0.03, 0.29, rope);
    m.block("metal", 3.36, 1.12, 0, 0.05, 0.2, 0.012, hex(0x7d8185), 0, 0.5, true);

    // Behind the mowers: stubble in rows, swaths as the scythe laid them, and the first stooks. Fresh straw is a model of its own without baked
    // shade: thin stalks let the light through, and shaded like a solid heap they came out nearly black.
    const f = fields[0], fc = Math.cos(f.ry), fs = Math.sin(f.ry), field = (x: number, z: number): number[] => { const u = x - f.w / 2; return [f.x + u * fc + z * fs, f.z - u * fs + z * fc]; };
    m.frame(0, 0, 0, 0);
    for (let k = 0; k < 30; k++) for (let i = 0; i < 150; i++) {
        const x = -0.15 - k * 0.185 + r.spread(0.04), z = -11.6 + i * 0.156 + r.spread(0.05);
        const p = field(x, z), y = g(p[0], p[1]);
        for (let q = 0; q < 2; q++) m.aim("thatch", leaf, p[0] + r.spread(0.03), y - 0.01, p[1] + r.spread(0.03), r.spread(0.35), 1, r.spread(0.35), 1, 0, 0.3, 0.016, r.range(0.07, 0.13), 0.4, vary(times(hex(0xc4a860), 1.5), r, 0.3));
    }
    for (let i = 0; i < 9; i++) {
        const p = field(-6.6 - (i % 3) * 2.3 + r.spread(0.4), -8.5 + Math.floor(i / 3) * 6.2 + r.spread(0.6));
        at(p[0], p[1], r.next() * 3);
        for (let k = 0; k < 6; k++) {
            const a = (k / 6) * 6.283, x = Math.cos(a) * 0.3, z = Math.sin(a) * 0.3;
            for (let q = 0; q < 9; q++) { const b = r.next() * 6.283, w = 0.1 * Math.sqrt(r.next()); m.pole("thatch", x * 1.25 + Math.cos(b) * w * 1.4, 0, z * 1.25 + Math.sin(b) * w * 1.4, x * 0.32 + Math.cos(b) * w, 0.98 + r.spread(0.05), z * 0.32 + Math.sin(b) * w, 0.028, vary2(r.next())); }
            straw(m, x * 0.3, 0.9, z * 0.3, 0.3, 0.34, 0.3, 20, times(strawNew, 1.6));
            m.aim("thatch", disc[0], x * 0.72, 0.58, z * 0.72, -x, 1.4, -z, 0, 0, 1, 0.23, 0.035, 0.23, hex(0x8f7638));
        }
    }

    // Where the roads part: a wayside shrine with a candle and a jug of flowers.
    at(-31.6, 19.6, 1.0);
    for (let k = 0; k < 3; k++) for (let i = 0; i < (k % 2 === 0 ? 3 : 2); i++) ashlar(m, k % 2 === 0 ? (i - 1) * 0.31 : (i - 0.5) * 0.46, 0.08 + k * 0.2, 0, k % 2 === 0 ? 0.305 : 0.455, 0.196, 0.44 - k * 0.012, hex(0xa39a88), "fklrt", { round: 0.03 });
    for (const e of [-0.36, 0.36]) m.beam("timber", e, 0.58, 0, e, 1.5, 0, 0.09, 0.28, darkOak);
    m.beam("board", -0.36, 1.04, -0.12, 0.36, 1.04, -0.12, 0.9, 0.03, greyOak);
    for (const e of [-1, 1]) m.beam("board", 0, 1.86, 0.04, e * 0.58, 1.46, 0.04, 0.5, 0.05, hex(0x5f4c3a), e * 0.55, 0, 0.8);
    // A plain carved cross, worn pale where hands touch it.
    m.beam("timber", 0, 0.6, -0.05, 0, 1.34, -0.05, 0.075, 0.05, paleOak);
    m.beam("timber", -0.2, 1.12, -0.05, 0.2, 1.12, -0.05, 0.075, 0.05, paleOak);
    for (const e of [-1, 1]) m.block("timber", e * 0.2, 1.12, -0.05, 0.05, 0.11, 0.055, paleOak, 0, 0, true);
    m.pole("clay", -0.2, 0.62, 0.1, -0.2, 0.74, 0.1, 0.03, cream);
    m.place("clay", disc[0], 0.2, 0.6, 0.12, 0.08, 0.11, 0.08, hex(0x8b4a30));
    tuft(m, 0.2, 0.7, 0.12, 0.16, 0.16, 0.16, 18, 2, hex(0xd8c84a));

    // Down by the river below the cottages: a hide laced into its frame to stretch.
    at(16.4, 15.6, -1.1);
    for (const e of [-0.85, 0.85]) { m.pole("timber", e, -0.2, 0, e, 2.0, -0.35, 0.075, oak); m.pole("timber", e, 1.7, -0.3, e * 1.05, -0.1, -1.15, 0.06, oak); }
    for (const y of [0.25, 1.88]) m.pole("timber", -1.0, y, -0.06 - y * 0.14, 1.0, y, -0.06 - y * 0.14, 0.065, oak);
    const hide = (a: number): number[] => { const k = 0.5 + 0.09 * Math.cos(a * 4 + 0.4) + 0.05 * Math.cos(a * 2); return [Math.cos(a) * k * 1.12, 1.06 + Math.sin(a) * k * 1.28]; };
    for (let i = 0; i < 18; i++) { const a = (i / 18) * 6.283, b = ((i + 1) / 18) * 6.283, p = hide(a), q = hide(b), back = (y: number): number => -0.06 - y * 0.14 - 0.02; m.sheet("cloth", new Vector3(p[0], p[1], back(p[1])), new Vector3(q[0], q[1], back(q[1])), new Vector3(0, 1.06, back(1.06)), new Vector3(0, 1.061, back(1.06)), 0.3, hex(0xb59a78), 0.004); }
    for (let i = 0; i < 18; i++) { const a = ((i + 0.5) / 18) * 6.283, p = hide(a), x = Math.max(-0.87, Math.min(0.87, Math.cos(a) * 1.3)), y = Math.max(0.27, Math.min(1.87, 1.06 + Math.sin(a) * 1.3)); m.pole("cloth", p[0] * 0.97, p[1], -0.07 - p[1] * 0.14, x, y, -0.06 - y * 0.14, 0.009, linen); }

    // The hay ladder against the big rick, and reed in bundles for somebody's roof by cottage E.
    at(66.5, 17.5, 0.8);
    for (const e of [-0.2, 0.2]) m.pole("timber", e, 0, 2.35, e * 0.8, 3.5, 1.05, 0.055, paleOak);
    for (let i = 0; i < 11; i++) { const v = (i + 0.7) / 11.5; m.pole("timber", -0.22 + 0.04 * v, 3.5 * v, 2.35 - 1.3 * v, 0.22 - 0.04 * v, 3.5 * v, 2.35 - 1.3 * v, 0.032, paleOak); }
    at(29.8, 21.8, 0.4);
    for (let k = 0; k < 3; k++) for (let i = 0; i < 5 - k; i++) {
        const x = (i - (4 - k) / 2) * 0.34, y = 0.17 + k * 0.29;
        for (let q = 0; q < 34; q++) { const a = r.next() * 6.283, w = 0.155 * Math.sqrt(r.next()); m.pole("thatch", x + Math.cos(a) * w, y + Math.sin(a) * w, -0.95 + r.spread(0.06), x + Math.cos(a) * w * 1.1, y + Math.sin(a) * w * 1.1, 0.95 + r.spread(0.1), 0.02, reed); }
        for (const z of [-0.5, 0.45]) m.aim("thatch", disc[0], x, y, z, 0, 0, 1, 0, 1, 0, 0.335, 0.03, 0.335, hex(0x7a6440));
    }

    // Left lying by the children: hoop and stick, a little cart on a string.
    at(22.0, -11.9, 0.7);
    for (let i = 0; i < 26; i++) { const a = (i / 26) * 6.283, b = ((i + 1.05) / 26) * 6.283; m.pole("timber", Math.cos(a) * 0.36, 0.022, Math.sin(a) * 0.36, Math.cos(b) * 0.36, 0.022, Math.sin(b) * 0.36, 0.024, paleOak); }
    m.pole("timber", 0.1, 0.03, 0.55, 0.62, 0.035, 0.3, 0.02, bark);
    m.block("board", 0.95, 0.12, -0.2, 0.26, 0.1, 0.16, hex(0x9a3a2c), 0.6, 0, true);
    for (const x of [-0.09, 0.09]) for (const e of [-1, 1]) m.aim("timber", disc[0], 0.95 + x * 0.83 + e * 0.05, 0.05, -0.2 - x * 0.56 + e * 0.075, 0.56 * e, 0, 0.83 * e, 0, 1, 0, 0.1, 0.02, 0.1, oak);

    const root = m.finish("tales", { radius: 1.0, samples: 20, ground: false });
    console.log("tales", m.triangles());
    void JETTY;
    return root;
}
/** Loose stalks lying or standing about, `n` of them in a space so wide, high and deep. */
function straw(m: Model, x: number, y: number, z: number, w: number, h: number, d: number, n: number, t: { r: number; g: number; b: number }): void {
    const r = m.rng;
    for (let i = 0; i < n * 3; i++) m.aim("thatch", leaf, x + r.spread(w * 0.5), y + r.next() * h, z + r.spread(d * 0.5), r.spread(1), r.range(-0.1, h > 0.25 ? 1.2 : 0.35), r.spread(0.6), 0, 1, 0.3, r.range(0.012, 0.022), r.range(0.22, 0.46), 0.5, vary(t, r, 0.3));
}
function vary2(k: number): { r: number; g: number; b: number } { const c = hex(k > 0.6 ? 0xc2a45c : k > 0.25 ? 0xb3944c : 0x9f8240); return c; }

// The watermill. Local origin: middle of the ground floor. South (+Z) faces the wheel, east the river, west the yard.
import { Object3D, Vector3 } from "three";
import { noise2, smooth } from "../src/world/noise";
import { MILL, STONES, WHEEL } from "../src/world/layout";
import { disc, hex, Model, Tint } from "./lib/kit";
import { Anchor, barrel, lantern, marker } from "./lib/house";
import { ashlar, beam, board, crook, gap, Gap, hewn, pegs, plate, quoins, shaded, times } from "./lib/build";
import { sack } from "./lib/props";
import { Pitched, pitchedTop, shingleRoof } from "./lib/roof";
import { door, Hole, iron, joists, stack, staves, stoneStorey, turnedStone, wallTie, window } from "./lib/walls";

const base = MILL.floor - 0.1;

export default function bake(): Object3D {
    const m = new Model(77), anchors: Anchor[] = [];
    const stone = hex(0xa89d89), oak = hex(0x776652), plank = hex(0x8f8676), ax = WHEEL.x - MILL.x, ay = WHEEL.y - base, thick = 0.62, W = MILL.w, D = MILL.d;
    /** Spray keeps the wall behind the wheel dark and green. */
    const shade = (side: number, x: number, y: number): Tint => {
        if (side !== 0) return { r: 1, g: 1, b: 1 };
        const k = 0.62 * smooth(3.3, 1.2, Math.hypot(x - ax, (y - 0.4) * 0.8) + 0.5 * noise2(x * 0.9, y * 1.1)) + 0.2 * smooth(1.5, -1.5, y);
        return { r: 1 - k * 0.72, g: 1 - k * 0.6, b: 1 - k * 0.84 };
    };
    const south: Hole[] = [{ side: 0, at: gap(ax, ay, 0.8, 0.8, true), sill: false }, { side: 0, at: gap(-3.55, 1.95, 0.9, 1.1), window: { bars: 4, glow: 0.9 } }];
    const rest: Hole[] = [
        // The big arch on the river side shows the gears at work.
        { side: 1, at: gap(-1.55, 1.42, 2.75, 2.92, true), sill: false }, { side: 1, at: gap(2.55, 1.9, 0.86, 1.1), window: { bars: 4, glow: 1 } },
        { side: 2, at: gap(-2.4, 1.9, 0.94, 1.1), window: { bars: 4 } }, { side: 2, at: gap(2.4, 1.9, 0.94, 1.1), window: { bars: 4 } },
        { side: 3, at: gap(0.35, 1.17, 1.9, 2.4, true), sill: false }, { side: 3, at: gap(-2.6, 1.8, 0.82, 1.0), window: { bars: 3, glow: 0.7 } },
    ];
    stoneStorey(m, W, D, -2.25, 3.7, thick, stone, south, { sides: [0], frame: oak, inside: true, quoins: false, shade, relief: 1.2 });
    stoneStorey(m, W, D, -2.25, 3.7, thick, stone, rest, { sides: [1, 2, 3], frame: oak, inside: true, quoins: false, foot: 0, ring: 0.3 });
    quoins(m, W, D, -2.25, 3.7, stone);
    m.frame(0, 0, D / 2, 0);
    wallTie(m, -1.5, 3.1, 0.04);
    wallTie(m, 4.1, 3.1, 0.04);
    // Bearing stone for the axle.
    ashlar(m, ax, ay - 0.62, 0.12, 1.1, 0.42, 0.62, times(stone, 0.6), "flrtb", { round: 0.05, plain: true });
    beam(m, ax - 0.5, ay - 0.31, 0.16, ax + 0.5, ay - 0.31, 0.16, 0.26, 0.34, times(oak, 0.7));

    // Ground floor boards and the ceiling above them.
    m.frame(0, 0, 0, 0);
    for (let i = 0; i < 28; i++) board(m, -4.55, -0.004, -3.68 + i * 0.272, 4.55, -0.004, -3.68 + i * 0.272, 0.268, 0.05, plank, 0, 0, 1, { step: 1.1, tone: () => 0.85 });
    const dim = times(oak, 0.5);
    plate(m, "oak", 2, 2, [-4.6, 3.66, -3.8, 4.6, 3.66, -3.8, -4.6, 3.66, 3.8, 4.6, 3.66, 3.8], [8.1 / 16, 0, 8.1 / 16, 3, 8.9 / 16, 0, 8.9 / 16, 3], [dim, dim, dim, dim], false, 0.02);
    for (let i = 0; i < 6; i++) beam(m, -4 + i * 1.6, 3.54, -3.8, -4 + i * 1.6, 3.54, 3.8, 0.22, 0.25, times(oak, 0.75), 1, 0, 0, { ends: "" });
    // Hurst frame that carries the stones.
    const hx = ax + STONES.x, hz = STONES.z;
    for (const px of [hx - 0.95, hx + 0.95]) for (const pz of [hz - 0.95, hz + 0.95]) beam(m, px, 0, pz, px, 1.68, pz, 0.26, 0.26, oak, 0, 1, 0, { ends: "" });
    for (const pz of [hz - 0.95, hz + 0.95]) {
        beam(m, hx - 1.25, 1.78, pz, hx + 1.25, 1.78, pz, 0.24, 0.26, oak);
        for (const e of [-1, 1]) crook(m, hx + e * 0.86, 1.05, hx + e * 0.3, 1.68, pz, e * 0.08, 0.15, 0.14, oak, { ends: "" });
    }
    for (let i = 0; i < 7; i++) board(m, hx - 1.05 + i * 0.35, 1.93, hz - 1.15, hx - 1.05 + i * 0.35, 1.93, hz + 1.15, 0.345, 0.06, plank, 0, 0, 1);
    turnedStone(m, hx, hz, [[0.75, 1.96], [0.755, 2.15], [0.73, 2.185], [0.3, 2.188], [0.01, 2.188]], hex(0xb5ad9c), 22);
    // Hopper beside the stones with a chute into the eye.
    const px = hx - 0.05, pz = hz - 1.02;
    for (let i = 0; i < 4; i++) {
        const a = i * Math.PI * 0.5, c = Math.cos(a), s = Math.sin(a);
        for (let k = 0; k < 3; k++) {
            const o = (k - 1) * 0.27;
            board(m, px + c * 0.14 - s * o * 0.4, 2.72, pz + s * 0.14 + c * o * 0.4, px + c * 0.46 - s * o, 3.28, pz + s * 0.46 + c * o, 0.27, 0.03, plank, c, s, -0.5);
        }
        beam(m, px + (c - s) * 0.38, 1.9, pz + (s + c) * 0.38, px + (c - s) * 0.38, 3.0, pz + (s + c) * 0.38, 0.07, 0.07, oak);
    }
    board(m, px, 2.7, pz + 0.05, hx, 2.5, hz - 0.1, 0.2, 0.025, plank, 0, 0, 1);
    for (const e of [-0.1, 0.1]) board(m, px + e, 2.74, pz + 0.05, hx + e, 2.54, hz - 0.1, 0.09, 0.022, plank, 1, 0);
    // Sacks of grain and flour.
    for (let i = 0; i < 11; i++) {
        const row = i % 4, up = i > 7 ? 1 : 0;
        sack(m, 3.55 - (i > 3 && i < 8 ? 0.52 : 0), up * 0.46, -1.25 - row * 0.58 + m.rng.spread(0.03), 0.52, 0.72);
    }
    barrel(m, 3.7, 0, -3.25, 0.62, 0.86, hex(0x5b4a3b));
    barrel(m, 2.9, 0, -3.3, 0.58, 0.8, hex(0x5b4a3b));
    // Lantern hung inside the arch, one by the yard door.
    m.frame(3.2, 0, 0.6, 0);
    lantern(m, 0, 2.55, 0, anchors, "lamp_gears");
    m.frame(-W / 2, 0, 0, -Math.PI / 2);
    lantern(m, 1.65, 2.35, 0.02, anchors, "lamp_yard");
    // Yard doors stand open.
    m.frame(0, 0, 0, 0);
    for (const e of [1, -1]) {
        const z0 = e > 0 ? 1.36 : -0.66;
        for (let i = 0; i < 5; i++) board(m, -5.12 - i * 0.18, 0.02, z0 + e * i * 0.045, -5.12 - i * 0.18, 2.05, z0 + e * i * 0.045, 0.176, 0.045, plank, 0.24, e, 0, { tone: (k) => 0.68 + 0.34 * Math.min(1, k * 5) });
        for (const y of [0.35, 1.7]) {
            board(m, -5.03, y, z0 - e * 0.045 - e * 0.02, -5.92, y, z0 + e * 0.18 - e * 0.045, 0.13, 0.035, oak, 0.24, -e);
            m.beam("metal", -5.0, y, z0 - e * 0.075, -5.7, y, z0 + e * 0.1, 0.05, 0.012, iron, 0.24, -e);
        }
    }

    // Boarded upper floor, reaching out a little over the stone.
    const j = 0.3, up0 = 3.78, y0 = up0 + 0.05, high = 2.35, top = y0 + high, w = W + j * 2, d = D + j * 2;
    const roof: Pitched = { x0: -w / 2 - 0.55, x1: w / 2 + 0.55, front: d / 2 + 0.55, back: -d / 2 - 0.55, eaveFront: top - 0.44, eaveBack: top - 0.44, ridge: top + 4.35, ridgeZ: 0, sag: 0.2, seed: 9.1 };
    const lights: Gap[][] = [
        [gap(-3.4, 5.15, 0.8, 0.86), gap(-0.2, 5.15, 0.8, 0.86), gap(3.4, 5.15, 0.8, 0.86)], [gap(-2.7, 5.15, 0.8, 0.86), gap(2.7, 5.15, 0.8, 0.86)], [gap(-2.4, 5.15, 0.76, 0.8), gap(2.4, 5.15, 0.76, 0.8)], [gap(-2.7, 5.15, 0.76, 0.8), gap(2.7, 5.15, 0.76, 0.8)],
    ];
    for (let side = 0; side < 4; side++) {
        const turn = side * Math.PI * 0.5, long = side % 2 === 0 ? w : d, off = side % 2 === 0 ? d / 2 : w / 2, h = long / 2, mine = lights[side];
        m.frame((off - j) * Math.sin(turn), 0, (off - j) * Math.cos(turn), turn);
        joists(m, -h + j + 0.1, h - j - 0.1, up0 - 0.03, -0.35, j + 0.06, oak, 0.52);
        m.frame(off * Math.sin(turn), 0, off * Math.cos(turn), turn);
        beam(m, -h - 0.06, y0 + 0.12, -0.05, h + 0.06, y0 + 0.12, -0.05, 0.22, 0.24, oak);
        beam(m, -h - 0.1, top - 0.02, -0.05, h + 0.1, top - 0.02, -0.05, 0.22, 0.24, oak);
        staves(m, -h + 0.12, h - 0.12, y0 + 0.2, top - 0.1, -0.02, plank, mine, undefined, 0.22);
        const posts = side % 2 === 0 ? [-h + 0.13, -1.85, 1.6, h - 0.13] : [-h + 0.13, -1.3, 1.3, h - 0.13];
        for (const x of posts) {
            beam(m, x, y0 + 0.18, -0.02, x, top - 0.1, -0.02, 0.23, 0.24, oak, 0, 1, 0, { ends: "" });
            pegs(m, x, y0 + 0.12, 0.085, 0, 0.04, oak);
            pegs(m, x, top - 0.02, 0.085, 0, 0.04, oak);
        }
        for (const e of [-1, 1]) crook(m, e * (h - 0.22), top - 1.15, e * (h - 1.0), top - 0.1, 0.03, e * 0.12, 0.15, 0.11, oak, { ends: "" });
        let k = 0;
        for (const g of mine) window(m, g.x, g.y, g.w - 0.18, g.h - 0.18, 0.045, oak, { bars: 3, glow: 0.6 + 0.2 * (k++ % 3), shutter: (side + k) % 2 === 0 ? "side" : "half" });
    }
    m.frame(0, 0, 0, 0);
    shingleRoof(m, roof, hex(0x796956), { wide: 0.16, show: 0.21, moss: 0.55, barge: hex(0x65563f) });
    for (const e of [1, -1]) {
        m.frame((e * w) / 2, 0, 0, (e * Math.PI) / 2);
        const under = (x: number): number => pitchedTop(roof, (e * w) / 2, -e * x) - 0.12, hatch = e < 0 ? [gap(0, top + 1.3, 1.1, 1.52)] : [gap(0, top + 1.5, 0.84, 0.9)];
        staves(m, -d / 2 + 0.05, d / 2 - 0.05, top + 0.08, top + 4.4, 0.0, plank, hatch, under, 0.22);
        beam(m, -d / 2, top + 0.02, 0.04, d / 2, top + 0.02, 0.04, 0.2, 0.18, oak);
        for (const x of [-2.4, 2.4]) beam(m, x, top + 0.1, 0.03, x, under(x), 0.03, 0.19, 0.16, oak, 0, 1, 0, { ends: "" });
        for (const x of [-0.86, 0.86]) beam(m, x, top + 0.1, 0.03, x, under(x), 0.03, 0.18, 0.16, oak, 0, 1, 0, { ends: "" });
        beam(m, -2.1, top + 2.18, 0.05, 2.1, top + 2.18, 0.05, 0.18, 0.16, oak);
        if (e > 0) {
            window(m, 0, top + 1.5, 0.66, 0.72, 0.05, oak, { bars: 3, glow: 0.9, shutter: "pair" });
            continue;
        }
        // Loading hatch and hoist beam over the yard.
        door(m, 0, top + 0.55, 1.05, 1.5, 0.06, oak, { straps: true, leaf: hex(0x8d7e69), glow: 0.4 });
        beam(m, 0, top + 2.62, -0.8, 0, top + 2.62, 1.32, 0.22, 0.26, oak, 1, 0);
        hewn(m, [0, top + 1.98, 0.08, 0, top + 2.2, 0.2, 0, top + 2.52, 0.72], 0.14, 0.15, oak, 1, 0, 0, { ends: "", step: 9 });
        m.aim("metal", disc[0], -0.025, top + 2.43, 1.12, 1, 0, 0, 0, 1, 0, 0.24, 0.05, 0.24, iron);
        const p = m.point(0, top + 2.32, 1.14, new Vector3());
        anchors.push({ name: "hoist", x: p.x, y: p.y, z: p.z });
        // A little roof keeps the rope dry.
        m.frame(-w / 2, 0, 0, Math.PI);
        shingleRoof(m, { x0: 0.02, x1: 1.26, front: 0.78, back: -0.78, eaveFront: top + 2.78, eaveBack: top + 2.78, ridge: top + 3.38, ridgeZ: 0, sag: 0.02, seed: 4.2 }, hex(0x796956), { wide: 0.14, show: 0.18, barge: hex(0x65563f), over: 0.3 });
    }
    m.frame(0, 0, 0, 0);
    anchors.push(stack(m, 3.3, -1.6, top + 1.2, roof.ridge + 0.75, 0.85, 0.75, stone, "smoke_0"));
    m.settle(0.085, 5);
    const root = shaded(m, "mill", { radius: 6, samples: 64, ground: false });
    marker(root, anchors);
    console.log("mill", m.triangles());
    return root;
}

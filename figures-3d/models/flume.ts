// Timber trough that brings the hill stream to the wheel, its trestles, and the stone race below. World coordinates.
import { BufferGeometry, Float32BufferAttribute, Mesh, MeshStandardMaterial, Object3D } from "three";
import { FLUME, MILL, RACE, WHEEL } from "../src/world/layout";
import { groundHeight } from "../src/world/height";
import { noise2 } from "../src/world/noise";
import { hex, Model } from "./lib/kit";
import { darkOak, greyOak, iron, oak, rubble } from "./lib/house";

export function groundPatch(x0: number, x1: number, z0: number, z1: number, step: number): Mesh {
    const nx = Math.ceil((x1 - x0) / step), nz = Math.ceil((z1 - z0) / step);
    const pos: number[] = [], nor: number[] = [], idx: number[] = [];
    for (let j = 0; j <= nz; j++) for (let i = 0; i <= nx; i++) {
        const x = x0 + ((x1 - x0) * i) / nx, z = z0 + ((z1 - z0) * j) / nz;
        pos.push(x, groundHeight(x, z), z);
        nor.push(0, 1, 0);
    }
    for (let j = 0; j < nz; j++) for (let i = 0; i < nx; i++) {
        const a = j * (nx + 1) + i;
        idx.push(a, a + nx + 1, a + 1, a + 1, a + nx + 1, a + nx + 2);
    }
    const g = new BufferGeometry();
    g.setAttribute("position", new Float32BufferAttribute(pos, 3));
    g.setAttribute("normal", new Float32BufferAttribute(nor, 3));
    g.setIndex(idx);
    return new Mesh(g, new MeshStandardMaterial());
}

export default function bake(): Object3D {
    const m = new Model(31);
    const at = (t: number): number[] => [FLUME.x0 + (FLUME.x1 - FLUME.x0) * t, FLUME.y0 + (FLUME.y1 - FLUME.y0) * t, FLUME.z0 + (FLUME.z1 - FLUME.z0) * t];
    const len = FLUME.x1 - FLUME.x0, bays = Math.round(len / 3.3), w = FLUME.width;
    for (let i = 0; i < bays; i++) {
        const a = at(i / bays), b = at((i + 1.012) / bays);
        for (let k = 0; k < 3; k++) m.beam("board", a[0], a[1] - 0.06, a[2] + (k - 1) * w * 0.33, b[0], b[1] - 0.06, b[2] + (k - 1) * w * 0.33, w * 0.325, 0.05, greyOak, 0, 0, 1);
        for (const side of [-1, 1]) {
            m.beam("board", a[0], a[1] + 0.09, a[2] + side * w * 0.52, b[0], b[1] + 0.09, b[2] + side * w * 0.52, 0.25, 0.05, greyOak, 0, side);
            m.beam("board", a[0], a[1] + 0.31, a[2] + side * w * 0.53, b[0], b[1] + 0.31, b[2] + side * w * 0.53, 0.2, 0.05, greyOak, 0, side);
        }
        for (const q of [0.05, 0.5]) {
            const c = at((i + q) / bays);
            m.beam("timber", c[0], c[1] - 0.15, c[2] - w * 0.78, c[0], c[1] - 0.15, c[2] + w * 0.78, 0.12, 0.13, oak, 1, 0);
            for (const side of [-1, 1]) m.beam("timber", c[0], c[1] - 0.2, c[2] + side * w * 0.63, c[0], c[1] + 0.5, c[2] + side * w * 0.63, 0.1, 0.1, oak, 1, 0);
            m.beam("timber", c[0], c[1] + 0.49, c[2] - w * 0.72, c[0], c[1] + 0.49, c[2] + w * 0.72, 0.09, 0.08, oak, 1, 0);
        }
        // Trestle: splayed legs, a cap, ties and cross braces.
        const c = at((i + 0.05) / bays);
        const top = c[1] - 0.22;
        const g0 = groundHeight(c[0], c[2] - 0.9), g1 = groundHeight(c[0], c[2] + 0.9);
        const tall = top - Math.min(g0, g1);
        if (tall < 0.35 || c[0] > WHEEL.x - 2.2) continue;
        const splay = Math.min(0.85, 0.2 + tall * 0.12);
        m.beam("timber", c[0], g0 - 0.25, c[2] - w * 0.45 - splay, c[0], top, c[2] - w * 0.42, 0.19, 0.19, darkOak, 1, 0);
        m.beam("timber", c[0], g1 - 0.25, c[2] + w * 0.45 + splay, c[0], top, c[2] + w * 0.42, 0.19, 0.19, darkOak, 1, 0);
        m.beam("timber", c[0], top - 0.02, c[2] - w * 0.8, c[0], top - 0.02, c[2] + w * 0.8, 0.2, 0.2, darkOak, 1, 0);
        if (tall > 1.6) {
            const y = Math.max(g0, g1) + tall * 0.34;
            m.beam("timber", c[0] + 0.1, y, c[2] - w * 0.45 - splay * 0.75, c[0] + 0.1, y, c[2] + w * 0.45 + splay * 0.75, 0.13, 0.09, oak, 1, 0);
            m.beam("timber", c[0] + 0.1, y + 0.1, c[2] - w * 0.42 - splay * 0.6, c[0] + 0.1, top - 0.2, c[2] + w * 0.4, 0.12, 0.07, oak, 1, 0);
            m.beam("timber", c[0] - 0.1, y + 0.1, c[2] + w * 0.42 + splay * 0.6, c[0] - 0.1, top - 0.2, c[2] - w * 0.4, 0.12, 0.07, oak, 1, 0);
        }
        if (tall > 1.9 && i < bays - 1) {
            const n = at((i + 1.05) / bays);
            const h = groundHeight(n[0], n[2] + 0.9);
            for (const side of [-1, 1]) m.beam("timber", c[0], g1 + tall * 0.4, c[2] + side * (w * 0.5 + splay * 0.55), n[0], Math.max(h + 0.6, n[1] - 0.6), n[2] + side * w * 0.5, 0.11, 0.07, oak, 0, side);
        }
    }
    // Spout and the sluice that meters the water.
    const e = at(1);
    m.beam("board", e[0], e[1] - 0.05, e[2], e[0] + 0.55, e[1] - 0.17, e[2], w * 0.98, 0.045, greyOak, 0, 0, 1);
    for (const side of [-1, 1]) {
        m.beam("board", e[0], e[1] + 0.06, e[2] + side * w * 0.5, e[0] + 0.5, e[1] - 0.06, e[2] + side * w * 0.5, 0.2, 0.045, greyOak, 0, side);
        m.beam("timber", e[0] - 0.9, e[1] - 0.2, e[2] + side * w * 0.66, e[0] - 0.9, e[1] + 1.25, e[2] + side * w * 0.66, 0.13, 0.13, oak, 1, 0);
        m.beam("timber", e[0] - 0.55, WHEEL.y - 2.6, e[2] + side * (WHEEL.width / 2 + 0.42), e[0] - 0.55, e[1] - 0.2, e[2] + side * (WHEEL.width / 2 + 0.3), 0.2, 0.2, darkOak, 1, 0);
    }
    m.beam("timber", e[0] - 0.55, e[1] - 0.25, e[2] - 1.1, e[0] - 0.55, e[1] - 0.25, e[2] + 1.1, 0.2, 0.2, darkOak, 1, 0);
    m.beam("timber", e[0] - 0.9, e[1] + 1.22, e[2] - w * 0.85, e[0] - 0.9, e[1] + 1.22, e[2] + w * 0.85, 0.15, 0.15, oak, 1, 0);
    for (let k = 0; k < 4; k++) m.beam("board", e[0] - 0.9, e[1] + 0.3, e[2] + (k - 1.5) * 0.23, e[0] - 0.9, e[1] + 0.84, e[2] + (k - 1.5) * 0.23, 0.225, 0.045, greyOak, 1, 0);
    m.beam("timber", e[0] - 0.93, e[1] + 0.8, e[2], e[0] - 0.93, e[1] + 1.6, e[2], 0.09, 0.07, oak, 1, 0);

    // Hillside end: a stone-lined cut running back into the slope.
    for (let i = 0; i < 26; i++) {
        const x = FLUME.x0 - i * 0.75 + 0.4, z = FLUME.z0 + 1.1 * Math.sin(i * 0.23);
        for (const side of [-1, 1]) {
            const s = 0.6 + m.rng.next() * 0.45;
            m.block("wetstone", x, FLUME.y0 + 0.12 + i * 0.035, z + side * (0.86 + m.rng.next() * 0.2), 0.8 * s + 0.25, 0.55 * s + 0.25, 0.5 * s + 0.2, rubble, m.rng.spread(0.7), m.rng.spread(0.2));
            if (m.rng.chance(0.6)) m.block("wetstone", x + 0.2, FLUME.y0 - 0.15 + i * 0.035, z + side * (1.35 + m.rng.next() * 0.5), s, s * 0.6, s * 0.7, rubble, m.rng.spread(1.5), m.rng.spread(0.3));
        }
    }

    // The race: retaining walls, coping and a worn stone floor.
    const x0 = RACE.x0, x1 = RACE.x1, zN = RACE.z - RACE.half, zS = RACE.z + RACE.half, floor = -0.75;
    const wet = hex(0x837a6b);
    const topAt = (x: number): number => Math.max(0.55, Math.min(1.62, groundHeight(x, zS + 1.1) + 0.06));
    m.wall("wetstone", x0 - 0.2, floor, zS + 0.2, 1, 0, x1 - x0 + 0.2, 2.5, 0.42, wet, { course: 0.29, stone: 0.52, core: false, top: (u) => topAt(x0 + u) - floor });
    const northAt = (x: number): number => Math.max(0.55, Math.min(1.7, groundHeight(x, zN - 1.3) + 0.1));
    m.wall("wetstone", x1, floor, zN - 0.2, -1, 0, x1 - (MILL.x + MILL.w / 2) + 0.1, 2.6, 0.42, wet, { course: 0.29, stone: 0.52, core: false, top: (u) => northAt(x1 - u) - floor });
    m.wall("wetstone", x0, floor, zS + 0.2, 0, -1, RACE.half * 2 + 0.4, 2.4, 0.42, wet, { course: 0.29, stone: 0.52, core: false });
    for (let x = x0 - 0.2; x < x1; x += 0.62) {
        const y = topAt(x) + 0.05;
        m.block("stone", x + 0.3, y, zS + 0.24, 0.6, 0.16, 0.62, rubble, m.rng.spread(0.04), m.rng.spread(0.03), true);
        if (x > MILL.x + MILL.w / 2) m.block("stone", x + 0.3, northAt(x) + 0.05, zN - 0.24, 0.6, 0.16, 0.62, rubble, m.rng.spread(0.04), m.rng.spread(0.03), true);
        for (let k = 0; k < 3; k++) m.block("wetstone", x + 0.3, floor + 0.08 + 0.05 * noise2(x * 2, k), RACE.z + (k - 1) * 0.76, 0.62, 0.22, 0.78, wet, m.rng.spread(0.1), 0);
    }
    // Post and rail beside the drop.
    for (let i = 0; i < 6; i++) {
        const x = x0 + 0.6 + i * 2.2, y = topAt(x);
        m.beam("timber", x, y - 0.3, zS + 0.72, x, y + 1.0, zS + 0.72, 0.12, 0.12, oak);
        if (i < 5) for (const h of [0.5, 0.92]) m.beam("timber", x, y + h, zS + 0.72, x + 2.2, topAt(x + 2.2) + h, zS + 0.72, 0.09, 0.06, greyOak);
    }
    m.beam("metal", e[0] - 0.95, e[1] + 1.4, e[2] - 0.12, e[0] - 0.95, e[1] + 1.4, e[2] + 0.12, 0.05, 0.05, iron, 1, 0);
    const root = m.finish("flume", { radius: 2.2, samples: 32, ground: false, blockers: [groundPatch(-66, -4, -4, 14, 1)] });
    console.log("flume", m.triangles());
    return root;
}

// Great barn: silvered weatherboard on a stone footing under a deep half-hipped thatch, doors open on the hay.
import { Object3D, Vector3 } from "three";
import { hex, Model } from "./lib/kit";
import { Anchor, lantern, marker } from "./lib/house";
import { ashlar, beam, board, crook, gap, hewn, log, pegs, plate, quoins, rubble, shaded, times } from "./lib/build";
import { freshStraw, hipEnd, nest, oldStraw, rafterTails, Skin, stem, thatched } from "./lib/roof";
import { iron, staves } from "./lib/walls";
import { noise2 } from "../src/world/noise";

export default function bake(): Object3D {
    const m = new Model(83), list: Anchor[] = [];
    const W = 13, D = 7.6, H = 3.3, base = 0.6, top = base + H, oak = hex(0x7d6d5a), plank = hex(0x9a8e7e), stone = hex(0xa1978a);
    const roof = new Skin({
        left: hipEnd(-W / 2 - 0.55, -5.0, 8.35, 5.6), right: hipEnd(W / 2 + 0.55, 5.0, 8.35, 5.6), front: D / 2 + 0.72, back: -D / 2 - 0.78, eaveFront: 3.72, eaveBack: 3.55, ridge: 8.72, ridgeZ: 0,
        thick: 0.4, sag: 0.26, seed: 83.2, round: 0, flare: 0.2, brows: [{ side: 1, x: 0, wide: 2.9, back: 0.1, up: 0.42 }],
    });
    // Footing, broken by the cart doors.
    for (let s = 0; s < 4; s++) {
        const long = s % 2 === 0 ? W : D, off = s % 2 === 0 ? D / 2 : W / 2, turn = (s * Math.PI) / 2, h = long / 2;
        m.frame(off * Math.sin(turn), 0, off * Math.cos(turn), turn);
        const runs = s === 0 ? [[-h, -1.78], [1.78, h]] : [[-h, h]];
        for (const q of runs) {
            rubble(m, q[0], q[1], -0.6, base, 0.06, stone, { foot: 0, relief: 1.3 });
            const c = times(stone, 0.8);
            plate(m, "rubble", 2, 2, [q[0], base, 0.065, q[1], base, 0.065, q[0], base, -0.3, q[1], base, -0.3], [64, 0, 64 + q[1] - q[0], 0, 64, 0.35, 64 + q[1] - q[0], 0.35], [c, c, c, c], false, 0.02);
        }
        // The inner face, seen across the threshing floor.
        m.frame((off - 0.34) * Math.sin(turn), 0, (off - 0.34) * Math.cos(turn), turn + Math.PI);
        for (const q of runs) rubble(m, -q[1], -q[0], 0, base, 0, times(stone, 0.8), { bare: true });
        m.frame(off * Math.sin(turn), 0, off * Math.cos(turn), turn);
        if (s === 0) for (const e of [-1, 1]) for (let k = 0; k < 2; k++) ashlar(m, e * (1.78 + (k === 0 ? 0.22 : 0.15)), 0.14 + k * 0.3, -0.14, k === 0 ? 0.46 : 0.32, 0.29, 0.44, stone, e < 0 ? "frt" : "flt");
        // Frame and boards.
        const gaps = s === 0 ? [gap(0, 1.9, 3.36, 3.6)] : s === 2 ? [gap(3.4, 2.6, 0.12, 0.9), gap(-3.2, 2.6, 0.12, 0.9)] : [gap(0, 2.6, 0.12, 0.9)], under = (x: number): number => roof.top(s === 1 ? W / 2 : -W / 2, x) - 0.5;
        staves(m, -h + 0.12, h - 0.12, base + 0.16, top + 0.02, 0.0, plank, gaps, undefined, 0.25);
        beam(m, -h - 0.05, base + 0.1, -0.04, s === 0 ? -1.7 : h + 0.05, base + 0.1, -0.04, 0.22, 0.24, oak);
        if (s === 0) beam(m, 1.7, base + 0.1, -0.04, h + 0.05, base + 0.1, -0.04, 0.22, 0.24, oak);
        beam(m, -h - 0.12, top, -0.03, h + 0.12, top, -0.03, 0.24, 0.26, oak);
        const posts = s === 0 ? [-h + 0.13, -4.2, 4.2, h - 0.13] : s === 2 ? [-h + 0.13, -3.9, -1.3, 1.3, 3.9, h - 0.13] : [-h + 0.13, -1.3, 1.3, h - 0.13];
        for (const x of posts) {
            beam(m, x, base + 0.15, -0.01, x, top - 0.08, -0.01, 0.24, 0.24, oak, 0, 1, 0, { ends: "" });
            pegs(m, x, base + 0.1, 0.085, 0, 0.04, oak);
        }
        if (s % 2 === 1) {
            staves(m, -h + 0.1, h - 0.1, top + 0.08, 6.2, 0.02, plank, [gap(0, 5.3, 0.62, 0.5)], (x) => Math.max(top + 0.1, under(x) + 0.1), 0.25);
            // Owl hole.
            const c = { r: 0.012, g: 0.01, b: 0.008 };
            plate(m, "oak", 2, 2, [-0.31, 5.05, -0.02, 0.31, 5.05, -0.02, -0.31, 5.55, -0.02, 0.31, 5.55, -0.02], [0.66, 0, 0.67, 0, 0.66, 0.1, 0.67, 0.1], [c, c, c, c], false, 0.01);
            beam(m, -0.45, 5.02, 0.06, 0.45, 5.02, 0.06, 0.08, 0.1, oak);
            for (const e of [-1, 1]) crook(m, e * 3.4, base + 0.3, e * 1.45, top - 0.2, 0.03, e * -0.2, 0.18, 0.12, oak, { ends: "" });
        }
    }
    m.frame(0, 0, 0, 0);
    // Aisle posts and ties seen through the doors.
    for (const x of [-1.95, 1.95]) for (const z of [-1.9, 1.7]) {
        hewn(m, [x, 0, z, x, 5.4, z], 0.34, 0.34, oak, 0, 0, 1, { ends: "" });
        for (const e of [-1, 1]) hewn(m, [x, 3.2, z, x + e * 0.3, 3.75, z, x + e * 0.95, 4.25, z], 0.18, 0.16, oak, 0, 0, 1, { ends: "", step: 9 });
    }
    for (const z of [-1.9, 1.7]) beam(m, -W / 2 + 0.3, 4.35, z, W / 2 - 0.3, 4.35, z, 0.28, 0.3, oak);
    for (const x of [-1.95, 1.95]) beam(m, x, 4.05, -D / 2, x, 4.05, D / 2, 0.28, 0.3, oak, 1, 0);
    // Doors folded back against the wall, held by long straps.
    for (const e of [-1, 1]) {
        const hx = e * 1.72, tip = e * 3.18, z0 = D / 2 + 0.16, z1 = D / 2 + 0.46, at = (v: number): number[] => [hx + (tip - hx) * v, z0 + (z1 - z0) * v];
        for (let i = 0; i < 6; i++) {
            const q = at((i + 0.5) / 6);
            board(m, q[0], 0.14 + m.rng.next() * 0.03, q[1], q[0], 3.42 + m.rng.spread(0.02), q[1], 0.24, 0.042, plank, -e * 0.2, 1, 0, { step: 0.5, tone: (k) => 0.68 + 0.34 * Math.min(1, k * 4) });
        }
        for (const y of [0.52, 1.82, 3.08]) {
            const a = at(0), b = at(1);
            board(m, a[0], y, a[1] + 0.045, b[0], y, b[1] + 0.045, 0.16, 0.04, oak, -e * 0.2, 1);
            m.beam("metal", a[0], y, a[1] + 0.07, a[0] + (b[0] - a[0]) * 0.72, y, a[1] + (b[1] - a[1]) * 0.72 + 0.07, 0.055, 0.012, iron, -e * 0.2, 1);
        }
        const a = at(0.02), b = at(0.98);
        board(m, a[0], 0.62, a[1] + 0.045, b[0], 1.74, b[1] + 0.045, 0.14, 0.036, oak, -e * 0.2, 1);
        hewn(m, [e * 1.74, -0.05, D / 2 - 0.02, e * 1.74, top - 0.05, D / 2 - 0.02], 0.3, 0.32, oak, 0, 0, 1, { ends: "" });
        crook(m, e * 1.62, 2.95, e * 0.75, 3.6, D / 2 - 0.02, e * -0.14, 0.18, 0.18, oak, { ends: "" });
    }
    beam(m, -2.0, 3.74, D / 2 - 0.02, 2.0, 3.74, D / 2 - 0.02, 0.3, 0.32, oak);
    ashlar(m, 0, 0.02, D / 2 + 0.05, 3.3, 0.16, 0.5, stone, "ft", { plain: true, round: 0.03 });
    // Threshing floor of planks, polished by flails.
    for (let i = 0; i < 12; i++) board(m, -1.6 + i * 0.29, 0.07, -D / 2 + 0.3, -1.6 + i * 0.29, 0.07, D / 2 - 0.15, 0.285, 0.05, hex(0xa3947f), 0, 0, 1, { step: 0.9 });
    const ground = hex(0x5e4b36);
    for (const e of [-1, 1]) plate(m, "daub", 2, 2, [e < 0 ? -W / 2 + 0.1 : 1.7, 0.05, D / 2 - 0.1, e < 0 ? -1.7 : W / 2 - 0.1, 0.05, D / 2 - 0.1, e < 0 ? -W / 2 + 0.1 : 1.7, 0.05, -D / 2 + 0.1, e < 0 ? -1.7 : W / 2 - 0.1, 0.05, -D / 2 + 0.1], [950, 30, 955, 30, 950, 37, 955, 37], [ground, ground, ground, ground], false, 0.02);
    // Hay: a heap with a skin of loose stems over a lumpy body.
    const r = m.rng, down = new Vector3(), up = new Vector3(), p = new Vector3();
    const heap = (cx: number, cz: number, rx: number, rz: number, high: number, stems: number): void => {
        const y = (a: number, q: number): number => 0.05 + high * Math.pow(Math.max(0, 1 - q), 0.62) * (1 + 0.14 * noise2(Math.cos(a) * 2 + cx, Math.sin(a) * 2 + q * 3));
        const pos: number[] = [], uv: number[] = [], col: { r: number; g: number; b: number }[] = [], n = 22, k = 9;
        for (let j = 0; j <= k; j++) for (let i = 0; i <= n; i++) {
            const a = (i / n) * Math.PI * 2, q = 1 - j / k, x = cx + Math.sin(a) * q * rx * (1 + 0.1 * noise2(a * 2, cx)), z = cz + Math.cos(a) * q * rz;
            pos.push(x, y(a, q), z);
            uv.push(a * 1.5, q * 2.4);
            col.push(times(freshStraw, 0.62 + 0.2 * noise2(x * 2, z * 2)));
        }
        plate(m, "thatch", k + 1, n + 1, pos, uv, col, false);
        for (let i = 0; i < stems; i++) {
            const a = r.next() * 6.283, q = Math.sqrt(r.next()) * 1.08;
            p.set(cx + Math.sin(a) * q * rx, y(a, Math.min(1, q)) + 0.02 + r.next() * 0.04, cz + Math.cos(a) * q * rz);
            down.set(Math.sin(a) * 0.7 + r.spread(1), -0.5 + r.spread(0.6), Math.cos(a) * 0.7 + r.spread(1)).normalize();
            up.set(Math.sin(a) * 0.5 + r.spread(0.3), 1, Math.cos(a) * 0.5 + r.spread(0.3)).normalize();
            stem(m, p.clone(), down, up, r.range(0.16, 0.46), r.range(0.007, 0.014), times(freshStraw, r.range(0.6, 1.25)));
        }
    };
    heap(-3.9, -0.6, 2.3, 2.9, 2.7, 9000);
    heap(4.2, -1.2, 2.0, 2.2, 1.9, 4500);
    heap(1.0, 2.5, 1.3, 1.2, 0.6, 3600);
    log(m, [0.45, 0.35, 2.7, 0.2, 1.9, 1.75], 0.034, plank, { sides: 6 });
    m.frame(-1.74, 0, D / 2 + 0.14, 0);
    lantern(m, 0.06, 2.45, 0.03, list, "lamp_0");
    m.frame(0, 0, 0, 0);
    thatched(m, roof, { tint: oldStraw, ridge: "rods", moss: 1, under: 1.1, patched: 0.9, reach: 0.85 });
    rafterTails(m, roof, 1, -W / 2 + 0.3, W / 2 - 0.3, D / 2, oak);
    rafterTails(m, roof, -1, -W / 2 + 0.3, W / 2 - 0.3, -D / 2, oak);
    // Storks have built on the ridge.
    nest(m, 4.35, roof.top(4.35, 0) + 0.12, 0, 1.15, 0.46);
    m.settle(0.12, 8);
    const root = shaded(m, "barn", { radius: 6.5, samples: 64 });
    marker(root, list);
    console.log("barn", m.triangles());
    return root;
}

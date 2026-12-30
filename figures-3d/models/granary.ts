// Granary raised on staddle stones, out of reach of rats and floods: posts grooved to hold thick planks, under a tall straw hat.
import { Object3D } from "three";
import { hex, Model } from "./lib/kit";
import { beam, board, crook, hewn, log, pegs, shaded } from "./lib/build";
import { hipEnd, oldStraw, rafterTails, Skin, thatched } from "./lib/roof";
import { door, lid, turnedStone, window } from "./lib/walls";

export default function bake(): Object3D {
    const m = new Model(91);
    const W = 5.2, D = 4.2, base = 0.95, y0 = base + 0.14, top = y0 + 2.12, oak = hex(0x83735f), plank = hex(0x978872), stone = hex(0xa49b89);
    m.frame(0, 0, 0, 0);
    for (const x of [-W / 2 + 0.4, 0, W / 2 - 0.4]) for (const z of [-D / 2 + 0.4, D / 2 - 0.4]) {
        turnedStone(m, x, z, [[0.24, -0.5], [0.23, 0.05], [0.17, 0.42], [0.15, 0.62], [0.2, 0.65], [0.39, 0.655], [0.42, 0.69], [0.4, 0.75], [0.27, 0.8], [0.05, 0.815]], stone);
    }
    for (const z of [-D / 2 + 0.4, D / 2 - 0.4]) beam(m, -W / 2 - 0.16, base - 0.05, z, W / 2 + 0.16, base - 0.05, z, 0.24, 0.26, oak);
    for (let i = 0; i < 6; i++) beam(m, -W / 2 + 0.2 + i * 0.96, base + 0.05, -D / 2 - 0.02, -W / 2 + 0.2 + i * 0.96, base + 0.05, D / 2 + 0.02, 0.16, 0.17, oak, 1, 0);
    for (let s = 0; s < 4; s++) {
        const len = s % 2 === 0 ? W : D, off = s % 2 === 0 ? D / 2 : W / 2, turn = (s * Math.PI) / 2, h = len / 2;
        m.frame(off * Math.sin(turn), 0, off * Math.cos(turn), turn);
        beam(m, -h - 0.1, y0 + 0.08, -0.06, h + 0.1, y0 + 0.08, -0.06, 0.2, 0.24, oak);
        beam(m, -h - 0.16, top - 0.06, -0.06, h + 0.16, top - 0.06, -0.06, 0.2, 0.24, oak);
        const posts = s === 0 ? [-h + 0.12, -1.15, -0.34, 0.94, h - 0.12] : s === 2 ? [-h + 0.12, -0.85, 0.85, h - 0.12] : [-h + 0.12, 0, h - 0.12];
        for (const x of posts) {
            beam(m, x, y0 + 0.12, -0.05, x, top - 0.1, -0.05, 0.2, 0.23, oak, 0, 1, 0, { ends: "" });
            pegs(m, x, y0 + 0.08, 0.065, 0, 0.035, oak);
            pegs(m, x, top - 0.06, 0.065, 0, 0.035, oak);
        }
        for (let i = 0; i < posts.length - 1; i++) {
            const a = posts[i] + 0.08, b = posts[i + 1] - 0.08;
            if (s === 0 && i === 2) {
                door(m, 0.3, y0 + 0.17, 0.92, 1.66, 0.055, oak, { straps: true, leaf: hex(0x6a5a45), glow: 0, frame: false });
                continue;
            }
            let y = y0 + 0.18, k = 0;
            while (y < top - 0.17) {
                const w = Math.min(top - 0.15 - y, m.rng.range(0.19, 0.28));
                if (s === 2 && i === 1 && y > 1.9 && y < 2.4) {
                    y += w;
                    continue;
                }
                board(m, k % 2 === 0 ? a : b, y + w / 2, -0.05, k % 2 === 0 ? b : a, y + w / 2 + m.rng.spread(0.006), -0.05, w - 0.004, 0.06, plank, 0, 1, 0, { step: b - a < 1.2 ? 0.16 : 0.4 });
                y += w;
                k++;
            }
            if (b - a > 1.4) crook(m, i === 0 ? a : b, y0 + 0.2, i === 0 ? b - 0.4 : a + 0.4, top - 0.2, 0.0, i === 0 ? -0.18 : 0.18, 0.16, 0.12, oak, { ends: "" });
        }
        if (s === 2) window(m, 0, 2.15, 0.7, 0.34, 0.03, oak, { bars: 5, glow: 0 });
    }
    m.frame(0, 0, 0, 0);
    lid(m, W - 0.2, D - 0.2, top - 0.1);
    const roof = new Skin({
        left: hipEnd(-W / 2 - 0.72, -0.95, 5.9, top - 0.18), right: hipEnd(W / 2 + 0.72, 0.95, 5.9, top - 0.18), front: D / 2 + 0.74, back: -D / 2 - 0.74, eaveFront: top - 0.14, eaveBack: top - 0.2, ridge: 6.45, ridgeZ: 0,
        thick: 0.33, sag: 0.05, seed: 91.6, round: 0.85, flare: 0.3, brows: [],
    });
    thatched(m, roof, { tint: oldStraw, ridge: "riders", moss: 0.9, under: 0.7, reach: 0.62, capOver: 0.3 });
    rafterTails(m, roof, 1, -W / 2 + 0.4, W / 2 - 0.4, D / 2, oak);
    // The steps can be drawn up at night.
    for (const e of [-0.29, 0.29]) hewn(m, [0.3 + e, -0.12, D / 2 + 1.27, 0.3 + e, base + 0.18, D / 2 + 0.12], 0.075, 0.13, oak, 1, 0, 0, { step: 0.6 });
    for (let i = 0; i < 5; i++) board(m, -0.0, 0.08 + i * 0.22, D / 2 + 1.06 - i * 0.2, 0.6, 0.08 + i * 0.22 + m.rng.spread(0.008), D / 2 + 1.06 - i * 0.2, 0.17, 0.038, plank, 0, 0, 1, { tone: () => 1.12 });
    log(m, [-2.1, 0.02, 2.75, -1.96, 1.9, 2.36], 0.035, plank, { sides: 6 });
    m.settle(0.05, 3);
    const root = shaded(m, "granary", { radius: 2.0 });
    console.log("granary", m.triangles());
    return root;
}

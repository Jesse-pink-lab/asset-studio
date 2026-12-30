// The washerwoman's cottage: two bays of crucks, thatch down to shoulder height, smoke out under the gable.
import { Object3D } from "three";
import { hex, Model } from "./lib/kit";
import { Anchor, marker } from "./lib/house";
import { beam, hewn, pegs, quoins, rubble, shaded } from "./lib/build";
import { gableEnd, hipEnd, rafterTails, Skin, straw, thatched } from "./lib/roof";
import { entry, firewood, framed, lid, light, overdoor, plinth, sooty } from "./lib/walls";

export default function bake(): Object3D {
    const m = new Model(41), list: Anchor[] = [];
    const W = 7.4, D = 5.2, foot = 0.32, top = 1.98, oak = hex(0x8f7d68), wash = hex(0xe2d8c2), stone = hex(0xa79c88);
    const roof = new Skin({
        left: gableEnd(-W / 2 - 0.36), right: hipEnd(W / 2 + 0.4, 2.9, 5.62, 4.1), front: 3.18, back: -3.26, eaveFront: 1.8, eaveBack: 1.66, ridge: 5.62, ridgeZ: 0,
        thick: 0.33, sag: 0.17, seed: 14.2, round: 0, flare: 0.16, brows: [{ side: 1, x: 0.1, wide: 1.25, back: 0.16, up: 0.4 }],
    });
    m.frame(0, 0, 0, 0);
    plinth(m, W + 0.1, D + 0.1, -0.7, foot, stone, (a, b) => rubble(m, a, b, -0.7, foot, 0, stone, { foot: 0.0, relief: 1.3 }), () => quoins(m, W + 0.1, D + 0.1, -0.5, foot, stone));
    // Long sides: low walls, square panels, small barred openings.
    m.frame(0, 0, D / 2, 0);
    framed(m, {
        x0: -W / 2, x1: W / 2, y0: foot, y1: top, uprights: [-2.55, -1.35, -0.42, 0.62, 1.7, 2.75], rails: [1.12], timber: oak, clay: wash, worn: 2, foot, sill: true, mended: [[5, 0]],
        sets: [
            entry(3, foot + 0.05, 0.84, 1.66, { straps: false, step: stone, low: 0.3, glow: 0.4 }),
            light(1, 1.36, 0.62, 0.44, { bars: 4, shutter: "side" }),
            light(5, 1.36, 0.5, 0.42, { bars: 3, shutter: "half" }),
        ],
    });
    overdoor(m, -0.42, 0.62, foot + 1.78, -0.08, (x) => roof.top(x, D / 2) - 0.36, oak);
    m.frame(0, 0, -D / 2, Math.PI);
    framed(m, {
        x0: -W / 2, x1: W / 2, y0: foot, y1: top, uprights: [-2.4, -1.2, 0, 1.25, 2.5], rails: [1.12], timber: oak, clay: wash, worn: 3, foot, broken: [[1, 1]], mended: [[4, 0], [3, 1]],
        sets: [light(3, 1.4, 0.5, 0.36, { bars: 3 })],
    });
    firewood(m, 0.4, 3.1, 0.02, 1.05, 0.02);
    m.frame(0, 0, 0, 0);
    // Gable towards the river: the cruck blades stand in the open, and smoke leaves by a barred hole under the ridge.
    for (const side of [1, 3]) {
        const turn = side * Math.PI * 0.5, at = side === 1 ? W / 2 : -W / 2, west = side === 3;
        m.frame(at, 0, 0, turn);
        const under = (x: number): number => roof.top(at, west ? x : -x) - 0.5;
        framed(m, {
            x0: -D / 2, x1: D / 2, y0: foot, y1: 5.2, uprights: west ? [-1.4, -0.36, 0.38, 1.44] : [-0.9, 0.9], rails: [1.18, 2.12, 3.5], timber: oak, clay: wash, worn: 2, foot, head: false, top: under, shade: west ? sooty(0, 4.35, 1.7, 0.72) : undefined,
            broken: west ? [[3, 1]] : [], mended: west ? [[0, 0]] : [[2, 0]], pins: false,
            sets: west ? [
                light(1, 1.62, 0.56, 0.46, { bars: 3, shutter: "top" }), light(2, 3.98, 0.5, 0.46, { bars: 3, glow: 0.25 }),
            ] : [light(1, 2.86, 0.44, 0.5, { bars: 2, shutter: "side" })],
        });
        for (const e of [-1, 1]) {
            // One curved oak, sawn down its middle, gave both blades. The hipped end only needs them as far as the collar.
            const p: number[] = [e * 2.5, 0.14, 0.03, e * 2.5, 0.8, 0.035, e * 2.4, 1.45, 0.035, e * 2.14, 2.1, 0.035, e * 1.72, 2.72, 0.03, e * 1.2, 3.4, 0.03];
            if (west) p.push(e * 0.62, 4.15, 0.025, e * 0.06, 4.82, 0.02);
            else p.push(e * 0.98, 3.7, 0.03);
            hewn(m, p, 0.29, 0.19, oak, 0, 0, 1, { ends: "a", step: 9, wane: 0.03, tone: (k) => west ? 1 - 0.45 * Math.max(0, k - 0.6) * 2 : 1 });
            pegs(m, e * 2.08, 2.12, 0.137, 0.035, 0.035, oak);
            pegs(m, e * 1.08, 3.5, 0.132, 0.035, 0.03, oak);
        }
        beam(m, -2.32, 2.12, 0.075, 2.32, 2.12, 0.075, 0.24, 0.12, oak);
        beam(m, -1.25, 3.5, 0.075, 1.25, 3.5, 0.075, 0.2, 0.11, oak);
    }
    m.frame(0, 0, 0, 0);
    lid(m, W - 0.2, D - 0.2, top - 0.1);
    thatched(m, roof, { tint: straw, ridge: "riders", soot: 0.5, moss: 0.8, under: 0.7, reach: 0.68 });
    rafterTails(m, roof, 1, -W / 2 + 0.2, W / 2 - 0.2, D / 2, oak);
    rafterTails(m, roof, -1, -W / 2 + 0.2, W / 2 - 0.2, -D / 2, oak);
    list.push({ name: "smoke_0", x: -W / 2 - 0.55, y: 4.35, z: 0 });
    m.settle(0.12, 41);
    const root = shaded(m, "cottageD", { radius: 2.2 });
    marker(root, list);
    for (const [look, q] of m.batches) console.log("  " + look, q.idx.length / 3);
    console.log("cottageD", m.triangles());
    return root;
}

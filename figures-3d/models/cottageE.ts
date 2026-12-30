// The gardener's cottage by the water meadow: walls of cleft planks under a great low thatch, hipped towards the weather and gabled towards the garden.
import { Object3D } from "three";
import { hex, Model } from "./lib/kit";
import { Anchor, marker } from "./lib/house";
import { beam, gap, log, pegs, plate, quoins, rubble, shaded, wattling } from "./lib/build";
import { gableEnd, hipEnd, rafterTails, Skin, straw, thatched } from "./lib/roof";
import { door, firewood, ladder, overdoor, plinth, staves, window, lid } from "./lib/walls";

export default function bake(): Object3D {
    const m = new Model(23), list: Anchor[] = [];
    const W = 8.2, D = 5.6, foot = 0.2, top = 1.86, oak = hex(0x968877), plank = hex(0x9c8f7d), stone = hex(0xa39a88);
    const roof = new Skin({
        left: hipEnd(-W / 2 - 0.66, -2.15, 5.0, 1.42), right: gableEnd(W / 2 + 0.42), front: 3.44, back: -3.5, eaveFront: 1.52, eaveBack: 1.4, ridge: 5.78, ridgeZ: 0,
        thick: 0.36, sag: 0.13, seed: 27.3, round: 1.5, flare: 0.26, brows: [{ side: 1, x: 0.68, wide: 1.45, back: 0.72, up: 0.14 }],
    });
    m.frame(0, 0, 0, 0);
    plinth(m, W + 0.12, D + 0.12, -0.6, foot, stone, (a, b) => rubble(m, a, b, -0.6, foot, 0, stone, { foot: -0.02, relief: 1.5 }), () => quoins(m, W + 0.12, D + 0.12, -0.45, foot, stone));
    for (let side = 0; side < 4; side++) {
        const turn = side * Math.PI * 0.5, len = side % 2 === 0 ? W : D, off = side % 2 === 0 ? D / 2 : W / 2, h = len / 2, right = side === 1;
        m.frame(off * Math.sin(turn), 0, off * Math.cos(turn), turn);
        beam(m, -h - 0.05, foot + 0.1, -0.09, h + 0.05, foot + 0.1, -0.09, 0.2, 0.22, oak, 0, 1, 0, { back: false });
        const gaps = side === 0 ? [gap(0.68, 1.1, 1.0, 1.7), gap(-2.0, 1.36, 0.6, 0.44), gap(2.75, 1.36, 0.6, 0.44)] : side === 2 ? [gap(-1.4, 1.36, 0.56, 0.4)] : right ? [gap(-1.55, 1.42, 0.56, 0.5)] : [];
        const plateY = right ? 2.3 : top;
        staves(m, -h + 0.1, h - 0.1, foot + 0.18, plateY - 0.1, -0.05, plank, gaps);
        const posts = side === 0 ? [-h + 0.12, -1.05, 0.08, 1.28, h - 0.12] : side === 2 ? [-h + 0.12, -0.7, 1.4, h - 0.12] : [-h + 0.12, -0.75, 0.85, h - 0.12];
        for (const x of posts) {
            beam(m, x, foot + 0.12, -0.07, x + m.rng.spread(0.02), plateY - 0.06, -0.07, 0.21, 0.24, oak, 0, 1, 0, { ends: "", back: false });
            pegs(m, x, foot + 0.1, 0.035, 0.0, 0.035, oak);
        }
        if (side === 0) {
            // The plate rises over the door.
            beam(m, -h - 0.12, top, -0.08, 0.16, top, -0.08, 0.2, 0.22, oak, 0, 1, 0, { back: false });
            beam(m, 1.2, top, -0.08, h + 0.12, top, -0.08, 0.2, 0.22, oak, 0, 1, 0, { back: false });
            door(m, 0.68, foot + 0.06, 0.88, 1.7, 0.05, oak, { straps: false, leaf: hex(0x8f7f6a), step: stone, low: 0.2, leafs: "hatch", glow: 0.35 });
            overdoor(m, 0.08, 1.28, foot + 1.86, -0.08, (x) => roof.top(x, D / 2) - 0.4, oak);
            window(m, -2.0, 1.36, 0.5, 0.36, 0.02, oak, { bars: 3, shutter: "top" });
            window(m, 2.75, 1.36, 0.5, 0.36, 0.02, oak, { bars: 3, shutter: "side" });
        } else {
            const past = right ? -0.42 : 0.12;
            beam(m, -h - past, plateY, -0.08, h + past, plateY, -0.08, 0.2, 0.22, oak, 0, 1, 0, { back: false });
        }
        if (side === 2) {
            window(m, -1.4, 1.36, 0.48, 0.34, 0.02, oak, { bars: 3 });
            firewood(m, 0.9, 3.6, 0.02, 1.0, 0.06);
        }
        if (right) {
            window(m, -1.55, 1.42, 0.46, 0.42, 0.02, oak, { bars: 3, shutter: "side" });
            // The gable is bare wattle, so the last of the smoke can find its way out.
            const under = (x: number): number => roof.top(W / 2, -x) - 0.46;
            const half = (y: number): number => {
                let x = 0;
                while (x < 2.6 && under(x) + 0.16 > y) x += 0.03;
                return x;
            };
            wattling(m, -2.6, 2.6, 2.4, 5.3, -0.06, hex(0x8d7a5e), half);
            const pos: number[] = [], uv: number[] = [];
            for (const k of [0, 1]) for (let i = 0; i <= 12; i++) {
                const x = -h + (len * i) / 12;
                pos.push(x, k === 0 ? 2.3 : Math.max(2.32, under(x) + 0.2), -0.13);
                uv.push(0.66, k);
            }
            plate(m, "oak", 2, 13, pos, uv, pos.map(() => ({ r: 0.02, g: 0.015, b: 0.01 })), false, 0.01);
            for (const x of [-1.5, 0, 1.5]) beam(m, x, 2.36, -0.02, x * 0.98, under(x) + 0.12, -0.02, 0.17, 0.15, oak, 0, 1, 0, { ends: "" });
            beam(m, -1.42, 3.72, 0.0, 1.42, 3.72, 0.0, 0.17, 0.14, oak);
            ladder(m, 0.6, 2.02, 0.13, 1.95, 0.13, 0.36, hex(0x8a7a66), true);
        }
    }
    m.frame(0, 0, 0, 0);
    lid(m, W - 0.3, D - 0.3, top - 0.1);
    thatched(m, roof, { tint: straw, ridge: "riders", soot: 1, moss: 0.9, under: 0.7, reach: 0.74 });
    rafterTails(m, roof, 1, -W / 2 + 0.7, W / 2 - 0.2, D / 2, oak);
    rafterTails(m, roof, -1, -W / 2 + 0.7, W / 2 - 0.2, -D / 2, oak);
    // A pole props the straw where it hangs lowest.
    log(m, [-3.5, -0.2, 3.25, -3.47, 1.32, 3.2], 0.09, oak, { sides: 7 });
    list.push({ name: "smoke_0", x: -2.45, y: 5.25, z: 0 });
    m.settle(0.1, 23);
    const root = shaded(m, "cottageE", { radius: 2.2 });
    marker(root, list);
    console.log("cottageE", m.triangles());
    return root;
}

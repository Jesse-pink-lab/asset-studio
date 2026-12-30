// The farmer's longhouse: people at one end, cattle at the other, under one long hipped thatch. Brown clay between heavy posts, never limewashed.
import { Object3D } from "three";
import { hex, Model } from "./lib/kit";
import { Anchor, marker } from "./lib/house";
import { beam, board, gap, log, pegs, quoins, rubble, shaded } from "./lib/build";
import { hipEnd, oldStraw, rafterTails, Skin, thatched } from "./lib/roof";
import { dark, entry, firewood, framed, ladder, lid, light, plinth, sooty, staves } from "./lib/walls";

export default function bake(): Object3D {
    const m = new Model(47), list: Anchor[] = [];
    const W = 12.2, D = 5.8, foot = 0.3, top = 2.02, oak = hex(0x84735f), clay = hex(0x8f7d66), stone = hex(0x9f9788), plank = hex(0x8b7c69);
    const roof = new Skin({
        left: hipEnd(-W / 2 - 0.62, -4.25, 5.55, 1.55), right: hipEnd(W / 2 + 0.62, 4.0, 5.45, 1.55), front: 3.52, back: -3.6, eaveFront: 1.68, eaveBack: 1.5, ridge: 6.3, ridgeZ: 0,
        thick: 0.38, sag: 0.24, seed: 47.7, round: 1.25, flare: 0.24, brows: [{ side: 1, x: 0, wide: 1.5, back: 0.62, up: 0.2 }, { side: 1, x: 4.1, wide: 1.5, back: 0.5, up: 0.16 }],
    });
    m.frame(0, 0, 0, 0);
    plinth(m, W + 0.12, D + 0.12, -0.6, foot, stone, (a, b) => rubble(m, a, b, -0.6, foot, 0, stone, { foot: 0, relief: 1.4 }), () => quoins(m, W + 0.12, D + 0.12, -0.45, foot, stone));
    const base = { y0: foot, y1: top, timber: oak, clay, worn: 9, foot, corner: 0.25, stud: 0.19 };
    // Front: hall door in the middle, byre door to the right with planked cattle stalls.
    m.frame(0, 0, D / 2, 0);
    framed(m, {
        ...base, x0: -W / 2, x1: W / 2, uprights: [-4.75, -3.4, -2.05, -0.68, 0.68, 2.05, 3.42, 4.82], rails: [1.12], broken: [[1, 1]],
        sets: [
            entry(4, foot + 0.04, 0.98, 1.78, { straps: false, leafs: "hatch", step: stone, low: 0.26, glow: 0.5 }),
            light(2, 1.42, 0.66, 0.42, { bars: 4, shutter: "side", glow: 0.8 }), light(0, 1.42, 0.5, 0.4, { bars: 3, shutter: "half", glow: 0.5 }),
            entry(7, foot + 0.02, 1.08, 1.72, { straps: false, leafs: "hatch", leaf: plank, step: stone, low: 0.26, glow: 0.05 }),
        ],
    });
    m.frame(0, 0, -D / 2, Math.PI);
    framed(m, {
        ...base, x0: -W / 2, x1: W / 2, uprights: [-4.6, -3.1, -1.55, 0, 1.55, 3.1, 4.6], rails: [1.12], broken: [[5, 0]],
        sets: [light(1, 1.4, 0.42, 0.3, { bars: 2, glow: 0 }), light(5, 1.42, 0.56, 0.4, { bars: 3, shutter: "top" })],
    });
    firewood(m, 0.5, 2.6, 0.02, 1.1, 0.03);
    ladder(m, -4.4, 1.0, 0.12, 2.6, 0.12, 0.36, hex(0x8a7a66), true);
    for (const side of [1, 3]) {
        const turn = side * Math.PI * 0.5, east = side === 1;
        m.frame(east ? W / 2 : -W / 2, 0, 0, turn);
        if (east) {
            // The byre end is closed with planks, drained by a gap at the sill.
            beam(m, -D / 2 - 0.04, foot + 0.1, -0.09, D / 2 + 0.04, foot + 0.1, -0.09, 0.21, 0.24, oak, 0, 1, 0, { back: false });
            staves(m, -D / 2 + 0.12, D / 2 - 0.12, foot + 0.24, top - 0.1, -0.06, plank, [gap(0.2, 1.3, 0.5, 0.3)]);
            dark(m, -0.05, 0.45, 1.15, 1.45, -0.09, 0);
            for (const x of [-D / 2 + 0.12, -1.0, 1.05, D / 2 - 0.12]) {
                beam(m, x, foot + 0.12, -0.07, x, top - 0.05, -0.07, 0.22, 0.25, oak, 0, 1, 0, { ends: "", back: false });
                pegs(m, x, foot + 0.1, 0.04, 0, 0.035, oak);
            }
            beam(m, -D / 2 - 0.12, top, -0.08, D / 2 + 0.12, top, -0.08, 0.21, 0.24, oak, 0, 1, 0, { back: false });
        } else framed(m, { ...base, x0: -D / 2, x1: D / 2, uprights: [-1.4, 0.05, 1.45], rails: [1.12], shade: sooty(0, 2.2, 1.6, 0.35), braces: [{ bay: 0, lean: 1, bow: 0.14 }, { bay: 3, lean: -1, bow: 0.14 }], sets: [light(1, 1.44, 0.46, 0.38, { bars: 3, glow: 0.6 })] });
    }
    m.frame(0, 0, 0, 0);
    lid(m, W - 0.3, D - 0.3, top - 0.1);
    thatched(m, roof, { tint: oldStraw, ridge: "riders", soot: 1, moss: 1.1, under: 0.75, reach: 0.8, patched: 1.2 });
    rafterTails(m, roof, 1, -W / 2 + 0.8, W / 2 - 0.8, D / 2, oak);
    rafterTails(m, roof, -1, -W / 2 + 0.8, W / 2 - 0.8, -D / 2, oak);
    // Hitching rail by the byre, a hay fork left against the wall, a board to scrape boots.
    log(m, [2.4, 1.02, 4.4, 4.2, 0.99, 4.45, 5.9, 1.04, 4.4], 0.09, oak, { ends: "ab" });
    for (const x of [2.6, 4.2, 5.7]) log(m, [x, -0.3, 4.36, x + 0.02, 1.1, 4.36], 0.12, oak, { ends: "b" });
    log(m, [-2.75, 0.02, 3.4, -2.62, 1.68, 3.02], 0.032, plank, { sides: 6 });
    for (const e of [-0.09, 0, 0.09]) log(m, [-2.62, 1.66, 3.03, -2.6 + e * 0.8, 1.8, 3.0, -2.6 + e, 2.0, 2.99], 0.016, plank, { sides: 4 });
    board(m, 0.75, foot - 0.02, 3.32, 1.25, foot - 0.02, 3.32, 0.12, 0.03, plank, 0, 0, 1);
    list.push({ name: "smoke_0", x: -4.55, y: 5.85, z: 0 });
    m.settle(0.1, 47);
    const root = shaded(m, "houseG", { radius: 2.2 });
    marker(root, list);
    console.log("houseG", m.triangles());
    return root;
}

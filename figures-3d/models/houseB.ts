// The clothier's house: gable to the square, each floor reaching out over the one below, with a shop counter on the street and a louvre on the ridge.
import { Object3D } from "three";
import { hex, Model } from "./lib/kit";
import { Anchor, lantern, marker } from "./lib/house";
import { beam, board, crook, hewn, pegs, quoins, rubble, shaded } from "./lib/build";
import { Pitched, pitchedTop, shingleRoof } from "./lib/roof";
import { entry, framed, joists, light, louvre, plinth } from "./lib/walls";

export default function bake(): Object3D {
    const m = new Model(31), list: Anchor[] = [];
    const W = 8.6, D = 6.2, F = D / 2, foot = 0.46, one = 2.95, J = 0.5, two = 5.35, J2 = 0.3, oak = hex(0x75634f), wash = hex(0xd8c09c), stone = hex(0xa1978a), front = F + J + J2, roofX0 = -F - 0.42, roofX1 = front + 0.38;
    // The ridge runs back from the street, so the roof is laid in a turned frame: its x is the house's z.
    const roof: Pitched = { x0: roofX0, x1: roofX1, front: W / 2 + 0.5, back: -W / 2 - 0.5, eaveFront: 5.02, eaveBack: 5.02, ridge: 10.0, ridgeZ: 0, sag: 0.1, seed: 31.5 };
    const under = (x: number, z: number): number => pitchedTop(roof, z, -x) - 0.13;
    m.frame(0, 0, 0, 0);
    plinth(m, W + 0.1, D + 0.1, -0.7, foot, stone, (a, b) => rubble(m, a, b, -0.7, foot, 0, stone, { foot: -0.05, relief: 1.1 }), () => quoins(m, W + 0.1, D + 0.1, -0.5, foot, stone));
    const style = { timber: oak, clay: wash, corner: 0.26, stud: 0.18, foot };
    m.frame(0, 0, F, 0);
    framed(m, {
        ...style, x0: -W / 2, x1: W / 2, y0: foot, y1: one, uprights: [-3.1, -1.35, 0.05, 1.38, 3.1], rails: [1.3], worn: 1, mended: [],
        sets: [
            light(1, 1.72, 1.36, 0.92, { bars: 0, mullions: 1, glow: 1, shutter: "top" }), entry(3, foot + 0.04, 0.98, 1.92, { straps: true, arch: true, step: stone, low: 0.42, leaf: hex(0x65563f) }), light(4, 1.72, 1.32, 0.92, { bars: 0, mullions: 1, glow: 1, shutter: "top" }),
        ],
        braces: [{ bay: 0, lean: -1, bow: 0.1 }, { bay: 5, lean: 1, bow: 0.1 }],
    });
    // The counters: the lower shutters drop to make tables on market days.
    for (const x of [-2.22, 2.24]) {
        for (let i = 0; i < 3; i++) board(m, x - 0.76, 1.2, 0.1 + i * 0.17, x + 0.76, 1.2, 0.1 + i * 0.17, 0.165, 0.035, hex(0x9a8a72), 0, 0, 1);
        for (const e of [-0.6, 0.6]) beam(m, x + e, 0.82, 0.02, x + e, 1.18, 0.44, 0.06, 0.07, oak, 1, 0, 0, { step: 2 });
    }
    joists(m, -W / 2 + 0.16, W / 2 - 0.16, one + 0.08, -0.3, J + 0.05, oak, 0.46);
    // First floor, close studded.
    m.frame(0, 0, F + J, 0);
    framed(m, {
        ...style, x0: -W / 2, x1: W / 2, y0: one + 0.17, y1: two, uprights: [-3.75, -3.3, -2.0, -1.55, -1.1, -0.65, 0.65, 1.1, 1.55, 2.0, 3.3, 3.75], rails: [], worn: 0,
        sets: [light(2, 4.28, 0.94, 1.0, { mullions: 2, glow: 0.9, transom: true }), light(6, 4.28, 0.94, 1.0, { mullions: 2, glow: 0.9, transom: true }), light(10, 4.28, 0.94, 1.0, { mullions: 2, glow: 0.7, transom: true })],
    });
    // Knees carry the overhang at the main posts.
    m.frame(0, 0, 0, 0);
    for (const x of [-W / 2 + 0.13, -1.35, 1.38, W / 2 - 0.13]) hewn(m, [x, one - 0.85, F - 0.02, x, one - 0.45, F + 0.1, x, one - 0.14, F + 0.27, x, one + 0.0, F + J - 0.02], 0.14, 0.15, oak, 1, 0, 0, { ends: "a", step: 9 });
    m.frame(0, 0, F + J, 0);
    joists(m, -W / 2 + 0.16, W / 2 - 0.16, two + 0.07, -0.3, J2 + 0.05, oak, 0.46);
    // The great gable.
    m.frame(0, 0, front, 0);
    const slope = (x: number): number => under(x, front);
    framed(m, {
        ...style, x0: -W / 2, x1: W / 2, y0: two + 0.16, y1: 9.7, uprights: [-3.3, -2.3, -1.35, -0.48, 0.48, 1.35, 2.3, 3.3], rails: [7.35], head: false, top: slope, pins: false, worn: 1, corner: 0.22,
        sets: [light(4, 6.55, 0.7, 0.86, { mullions: 1, glow: 0.7, shutter: "pair" }), light(4, 8.25, 0.5, 0.5, { bars: 3, glow: 0.2 })],
    });
    for (const e of [-1, 1]) {
        hewn(m, [e * 3.95, two + 0.42, 0.02, e * 3.1, 6.9, 0.02, e * 1.75, 8.3, 0.02, e * 0.12, 9.62, 0.02], 0.2, 0.12, oak, 0, 0, 1, { ends: "", step: 9 });
        crook(m, e * 2.2, two + 0.36, e * 1.45, 7.26, -0.02, e * -0.1, 0.16, 0.12, oak, { ends: "" });
        pegs(m, e * 3.32, 7.35, 0.03, 0.03, 0, oak);
    }
    // Sides and back.
    for (const side of [1, 2, 3]) {
        const turn = side * Math.PI * 0.5, long = side === 2 ? W : D, off = side === 2 ? F : W / 2, h = long / 2;
        m.frame(off * Math.sin(turn), 0, off * Math.cos(turn), turn);
        framed(m, {
            ...style, x0: -h, x1: h, y0: foot, y1: one, uprights: side === 2 ? [-2.8, -1.35, 0.1, 1.5, 2.9] : [-1.55, 0, 1.55], rails: [1.42], worn: 2, broken: side === 1 ? [[2, 0]] : [], mended: side === 3 ? [[1, 0]] : [[0, 1]],
            sets: side === 2 ? [entry(3, foot + 0.04, 0.88, 1.8, { straps: false, step: stone, low: 0.42 }), light(1, 1.9, 0.7, 0.62, { bars: 4 })] : [light(side === 1 ? 1 : 2, 1.92, 0.72, 0.62, { bars: 4, shutter: "side" })],
        });
        const a = side === 1 ? -h - J : -h, b = side === 3 ? h + J : h;
        framed(m, {
            ...style, x0: a, x1: b, y0: one, y1: two, uprights: side === 2 ? [-2.8, -1.35, 0.1, 1.5, 2.9] : [-1.55, 0, 1.55], rails: [4.1], worn: 1, braces: [{ bay: 0, lean: 1, bow: 0.14 }, { bay: side === 2 ? 5 : 3, lean: -1, bow: 0.14 }],
            sets: [light(side === 2 ? 2 : 1, 4.2, 0.62, 0.7, { bars: 3, shutter: "side" })],
        });
        if (side === 2) framed(m, { ...style, x0: -h, x1: h, y0: two, y1: 9.7, uprights: [-2.8, -1.35, 0.1, 1.5, 2.9], rails: [6.6, 7.9], head: false, top: (x) => under(-x, -F), pins: false, worn: 2, broken: [[2, 1]] });
    }
    m.frame(0, 0, 0, -Math.PI / 2);
    shingleRoof(m, roof, hex(0x7a6a58), { wide: 0.16, show: 0.2, thick: 0.022, barge: hex(0x6c5d4c), moss: 0.45, soot: (x, z) => Math.max(0, 1 - Math.hypot(x + 0.9, z * 0.8) / 1.5) * 0.6 });
    louvre(m, -0.9, 9.92, 0, 1.0, 0.72, 0.62, oak);
    shingleRoof(m, { x0: -1.62, x1: -0.18, front: 0.6, back: -0.6, eaveFront: 10.52, eaveBack: 10.52, ridge: 11.0, ridgeZ: 0, sag: 0, seed: 3 }, hex(0x6f5f4f), { wide: 0.13, show: 0.15, thick: 0.016, tails: false });
    m.frame(0, 0, F, 0);
    lantern(m, -0.95, 2.1, 0.05, list, "lamp_0");
    m.frame(0, 0, 0, 0);
    list.push({ name: "smoke_0", x: 0, y: 10.45, z: -0.9 });
    m.settle(0.1, 31);
    const root = shaded(m, "houseB", { radius: 2.2 });
    marker(root, list);
    console.log("houseB", m.triangles());
    return root;
}

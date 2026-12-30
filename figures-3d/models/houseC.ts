// The yeoman's hall on the square: an open hall between two jettied ends, all under one hipped thatch. The eave flies past the hall on curved braces.
import { Object3D } from "three";
import { hex, Model } from "./lib/kit";
import { Anchor, marker } from "./lib/house";
import { beam, crook, log, pegs, quoins, rubble, shaded } from "./lib/build";
import { hipEnd, rafterTails, Skin, straw, thatched } from "./lib/roof";
import { entry, framed, joists, lid, light, Opening, plinth } from "./lib/walls";

export default function bake(): Object3D {
    const m = new Model(37), list: Anchor[] = [];
    const W = 9.6, D = 5.8, F = D / 2, J = 0.46, foot = 0.42, floor = 2.36, top = 4.3, bay = 2.7, oak = hex(0x82715d), wash = hex(0xe8e1d2), stone = hex(0xa39a88);
    const roof = new Skin({
        left: hipEnd(-W / 2 - 0.56, -2.35, 7.7, 3.72), right: hipEnd(W / 2 + 0.56, 2.35, 7.7, 3.72), front: F + J + 0.58, back: -F - 0.62, eaveFront: 3.86, eaveBack: 3.72, ridge: 8.35, ridgeZ: 0.16,
        thick: 0.36, sag: 0.14, seed: 37.2, round: 0.5, flare: 0.2, brows: [],
    });
    m.frame(0, 0, 0, 0);
    plinth(m, W + 0.1, D + 0.1, -0.7, foot, stone, (a, b) => rubble(m, a, b, -0.7, foot, 0, stone, { foot: -0.05, relief: 1.2 }), () => quoins(m, W + 0.1, D + 0.1, -0.5, foot, stone));
    const hall = W / 2 - bay, style = { timber: oak, clay: wash, corner: 0.24, stud: 0.17, foot };
    // The hall between the ends: a tall window of four lights, and the door at its low end where the bay begins.
    m.frame(0, 0, F, 0);
    framed(m, {
        ...style, x0: -hall, x1: hall, y0: foot, y1: top, uprights: [-1.1, 0.72], rails: [1.55, 3.3], worn: 1, mended: [[2, 0]],
        braces: [{ bay: 0, lean: 1, bow: 0.12, from: 0.0, to: 0.5 }],
        sets: [light(1, 2.5, 1.36, 1.5, { mullions: 3, bars: 0, transom: true, glow: 1, shutter: "pair" }), light(2, 2.45, 0.7, 0.8, { bars: 4, glow: 0.7 })],
    });
    // Flying plate across the recess, held by a pair of great curved braces.
    beam(m, -hall - 0.1, top - 0.12, J - 0.09, hall + 0.1, top - 0.12, J - 0.09, 0.26, 0.24, oak);
    for (const e of [-1, 1]) {
        crook(m, e * (hall - 0.02), 3.05, e * (hall - 1.05), top - 0.24, J - 0.1, e * -0.26, 0.2, 0.17, oak);
        pegs(m, e * (hall - 0.9), top - 0.2, J + 0.035, 0.03, 0, oak);
    }
    for (const e of [-1, 1]) {
        const a = e < 0 ? -W / 2 : hall, b = e < 0 ? -hall : W / 2;
        m.frame(0, 0, F, 0);
        const low: Opening[] = e < 0 ? [entry(1, foot + 0.04, 0.94, 1.72, { straps: true, arch: true, step: stone, low: 0.38, leaf: hex(0x7f6d56) })] : [light(1, 1.5, 0.72, 0.62, { bars: 4, shutter: "side" })];
        framed(m, { ...style, x0: a, x1: b, y0: foot, y1: floor, uprights: e < 0 ? [a + 1.28] : [a + 0.75, a + 1.92], rails: [1.34], worn: 2, sets: low, mended: e > 0 ? [[2, 0]] : [] });
        joists(m, a + 0.12, b - 0.12, floor + 0.06, -0.3, J + 0.06, oak, 0.42);
        m.frame(0, 0, F + J, 0);
        // Upstairs the studs stand close, to show what the owner could afford.
        framed(m, { ...style, x0: a, x1: b, y0: floor + 0.14, y1: top, uprights: [a + 0.6, a + 1.0, a + 1.72, a + 2.12], rails: [], worn: 0, stud: 0.18, sets: [light(2, 3.42, 0.5, 0.72, { mullions: 1, glow: 0.8, shutter: "pair" })] });
        // Cheeks of the overhang where it meets the hall.
        const inner = e < 0 ? b : a;
        m.frame(inner - e * 0.0, 0, F + J, e < 0 ? Math.PI / 2 : -Math.PI / 2);
        framed(m, { ...style, x0: e < 0 ? 0 : -J, x1: e < 0 ? J : 0, y0: floor + 0.14, y1: top, uprights: [], rails: [], corner: 0.16, worn: 0, pins: false });
    }
    m.frame(0, 0, 0, 0);
    // Back and ends.
    m.frame(0, 0, -F, Math.PI);
    framed(m, {
        ...style, x0: -W / 2, x1: W / 2, y0: foot, y1: top, uprights: [-3.4, -2.05, -0.7, 0.75, 2.1, 3.45], rails: [1.7, 3.0], worn: 3, broken: [[4, 1]], mended: [[2, 0]], braces: [{ bay: 0, lean: 1, bow: 0.16 }, { bay: 6, lean: -1, bow: 0.16 }],
        sets: [light(2, 2.4, 0.7, 0.7, { bars: 4, glow: 0.6 }), entry(5, foot + 0.04, 0.88, 1.7, { straps: false, step: stone, low: 0.38 })],
    });
    for (const side of [1, 3]) {
        const turn = side * Math.PI * 0.5, sgn = side === 1 ? -1 : 1;
        m.frame(side === 1 ? W / 2 : -W / 2, 0, 0, turn);
        framed(m, { ...style, x0: -F, x1: F, y0: foot, y1: floor, uprights: [-1.5, 0, 1.5], rails: [1.34], worn: 2, sets: [light(side === 1 ? 1 : 2, 1.52, 0.56, 0.5, { bars: 3, shutter: "side" })] });
        framed(m, { ...style, x0: sgn > 0 ? -F : -F - J, x1: sgn > 0 ? F + J : F, y0: floor, y1: top, uprights: [-1.5, 0, 1.5], rails: [3.4], worn: 1, braces: [{ bay: 0, lean: 1, bow: 0.12 }, { bay: 3, lean: -1, bow: 0.12 }], sets: [light(1, 3.4, 0.5, 0.6, { bars: 3, glow: 0.4 })] });
    }
    m.frame(0, 0, 0, 0);
    lid(m, W - 0.3, D - 0.3, top - 0.1);
    for (const e of [-1, 1]) {
        m.frame(e * (W / 2 - bay / 2), 0, F + J / 2 - 0.1, 0);
        lid(m, bay - 0.1, J + 0.1, top - 0.1);
    }
    m.frame(0, 0, 0, 0);
    thatched(m, roof, { tint: straw, ridge: "rods", soot: 0.8, moss: 0.6, under: 0.6, patched: 0.6, reach: 0.78 });
    rafterTails(m, roof, -1, -W / 2 + 0.4, W / 2 - 0.4, -F, oak);
    // Two poles before the house carry the ropes strung across the square on market days.
    for (const p of [[-2.2, 4.25, 3.0], [-0.43, 4.58, 2.86]]) log(m, [p[0], -0.4, p[1], p[0] + 0.02, 1.6, p[1] + 0.01, p[0] - 0.01, p[2], p[1]], 0.09, hex(0x6f6455), { sides: 7, ends: "b", taper: 0.25 });
    list.push({ name: "smoke_0", x: -2.6, y: 8.0, z: 0.16 });
    m.settle(0.1, 37);
    const root = shaded(m, "houseC", { radius: 2.2 });
    marker(root, list);
    console.log("houseC", m.triangles());
    return root;
}

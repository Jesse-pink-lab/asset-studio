// The Weir Inn: a stone hall below, two jettied storeys of oak above, and a gabled bay over the door, facing the square.
import { Object3D } from "three";
import { hex, Model } from "./lib/kit";
import { Anchor, lantern, marker } from "./lib/house";
import { beam, board, crook, gap, hewn, pegs, shaded } from "./lib/build";
import { Pitched, pitchedTop, shingleRoof } from "./lib/roof";
import { door, framed, Hole, joists, light, stack, stoneStorey } from "./lib/walls";

export default function bake(): Object3D {
    const m = new Model(11), list: Anchor[] = [];
    const W = 11.4, D = 7, F = D / 2, one = 3.12, J = 0.44, two = 5.62, oak = hex(0x6c5b48), wash = hex(0xddd4c1), stone = hex(0xa79d8c), fw = W + 2 * J, fd = D + 2 * J;
    const roof: Pitched = { x0: -fw / 2 - 0.45, x1: fw / 2 + 0.45, front: fd / 2 + 0.55, back: -fd / 2 - 0.55, eaveFront: 5.22, eaveBack: 5.22, ridge: 10.35, ridgeZ: 0, sag: 0.16, seed: 11.9 };
    const under = (x: number, z: number): number => pitchedTop(roof, x, z) - 0.13, way = gap(0.7125, 1.42, 1.44, 2.56, true);
    // Ground floor in stone: the cellar, the tap and the kitchen.
    const holes: Hole[] = [
        { side: 0, at: way }, { side: 0, at: gap(-3.9, 1.78, 1.5, 1.14), window: { mullions: 2, bars: 0, glow: 1, transom: false } }, { side: 0, at: gap(-1.6, 1.78, 0.92, 1.14), window: { mullions: 1, glow: 1 } }, { side: 0, at: gap(3.9, 1.78, 1.5, 1.14), window: { mullions: 2, glow: 1 } },
        { side: 1, at: gap(-1.6, 1.78, 0.9, 0.96), window: { bars: 4, glow: 0.8 } }, { side: 1, at: gap(1.5, 1.78, 0.9, 0.96), window: { bars: 4, glow: 0.6 } }, { side: 3, at: gap(-1.4, 1.78, 0.9, 0.96), window: { bars: 4, glow: 0.8 } }, { side: 3, at: gap(1.7, 1.78, 0.9, 0.96), window: { bars: 4, glow: 0.7 } },
        { side: 2, at: gap(-2.6, 1.78, 0.9, 0.96), window: { bars: 4 } }, { side: 2, at: gap(2.6, 1.78, 0.9, 0.96), window: { bars: 4 } },
    ];
    stoneStorey(m, W, D, -0.7, one, 0.5, stone, holes, { foot: 0.02, frame: oak, dressed: hex(0xb3a891) });
    m.frame(0, 0, F, 0);
    door(m, way.x, 0.2, 1.14, 2.02, -0.26, oak, { straps: true, arch: true, leaf: hex(0x5c4c37), step: stone, low: 0.2, stepWide: 1.7, glow: 0.9 });
    // Carved boards fill the head of the arch.
    for (let i = 0; i < 6; i++) {
        const x = way.x - 0.66 + i * 0.264, y = 1.98 + Math.sqrt(Math.max(0.01, 0.52 - (x - way.x) ** 2));
        beam(m, x, 2.3, -0.24, x, y + 0.02, -0.24, 0.262, 0.05, oak, 0, 1, 0, { ends: "" });
    }
    const style = { timber: oak, clay: wash, corner: 0.27, stud: 0.18 }, span = [-4.72, -3.75, -2.85, -1.95, -1.05, -0.2, 1.62, 2.45, 3.3, 4.15, 5.0];
    for (let side = 0; side < 4; side++) {
        const turn = side * Math.PI * 0.5, low = side % 2 === 0 ? W : D, len = side % 2 === 0 ? fw : fd, off = side % 2 === 0 ? fd / 2 : fw / 2, h = len / 2;
        m.frame((off - J) * Math.sin(turn), 0, (off - J) * Math.cos(turn), turn);
        joists(m, -low / 2 + 0.1, low / 2 - 0.1, one + 0.09, -0.3, J + 0.05, oak, 0.47);
        m.frame(off * Math.sin(turn), 0, off * Math.cos(turn), turn);
        if (side === 0) framed(m, {
            ...style, x0: -h, x1: h, y0: one + 0.18, y1: two, uprights: span, rails: [3.72], worn: 0,
            sets: [light(1, 4.55, 0.66, 1.0, { mullions: 1, transom: true, glow: 0.9 }), light(3, 4.55, 0.66, 1.0, { mullions: 1, transom: true, glow: 1 }), light(8, 4.55, 0.62, 1.0, { mullions: 1, transom: true, glow: 0.8 }), light(10, 4.55, 0.62, 1.0, { mullions: 1, transom: true, glow: 0.9 })],
            braces: [{ bay: 0, lean: 1, bow: 0.12 }, { bay: 11, lean: -1, bow: 0.12 }],
        });
        else framed(m, {
            ...style, x0: -h, x1: h, y0: one + 0.18, y1: two, uprights: side === 2 ? [-4.7, -3.4, -2.1, -0.8, 0.6, 1.9, 3.2, 4.6] : [-2.6, -1.35, 0, 1.35, 2.6], rails: [4.35], worn: 1, mended: side === 3 ? [[2, 0]] : [],
            braces: [{ bay: 0, lean: 1, bow: 0.14 }, { bay: side === 2 ? 8 : 5, lean: -1, bow: 0.14 }],
            sets: side === 2 ? [light(2, 4.5, 0.7, 0.8, { bars: 4, shutter: "side" }), light(6, 4.5, 0.7, 0.8, { bars: 4, shutter: "side" })] : [light(1, 4.5, 0.66, 0.9, { mullions: 1, glow: 0.8, shutter: "pair" }), light(4, 4.5, 0.66, 0.9, { mullions: 1, glow: 0.7 })],
        });
        if (side % 2 === 1) {
            // End gables with a jetty of their own, a collar and curved struts.
            const e = side === 1 ? 1 : -1, at = (x: number): number => under(e * fw / 2, -e * x);
            framed(m, { ...style, x0: -h, x1: h, y0: two, y1: 10.2, uprights: [-2.9, -1.95, -1.0, 0, 1.0, 1.95, 2.9], rails: [7.2, 8.5], head: false, top: at, pins: false, worn: 1, corner: 0.22, sets: [light(3, 6.7, 0.52, 0.72, { bars: 2, glow: 0.5 }), light(4, 6.7, 0.52, 0.72, { bars: 2, glow: 0.5 })] });
            for (const k of [-1, 1]) {
                crook(m, k * 3.35, two + 0.3, k * 1.2, 8.4, 0.02, k * -0.24, 0.18, 0.12, oak, { ends: "" });
                pegs(m, k * 1.25, 8.42, 0.09, 0.03, 0, oak);
            }
        }
    }
    // The gabled bay over the way in, carried on knees.
    const B = 1.02, bx = way.x, out = F + J + 0.62, high = 7.35, peak = 9.1;
    m.frame(bx, 0, out, 0);
    for (const e of [-1, 1]) hewn(m, [e * (B - 0.1), one - 0.62, -0.62 - J + 0.05, e * (B - 0.1), one - 0.3, -0.55, e * (B - 0.1), one + 0.02, -0.28, e * (B - 0.1), one + 0.16, -0.02], 0.17, 0.18, oak, 1, 0, 0, { ends: "a", step: 9 });
    const bay: Pitched = { x0: -3.0, x1: 0.42, front: B + 0.36, back: -B - 0.36, eaveFront: 6.95, eaveBack: 6.95, ridge: peak, ridgeZ: 0, sag: 0.03, seed: 5.5 };
    framed(m, { ...style, x0: -B, x1: B, y0: one + 0.18, y1: high, uprights: [-0.4, 0.4], rails: [3.86, 5.5, 5.86], worn: 0, corner: 0.2, stud: 0.15, sets: [light(0, 4.7, 0.36, 1.0, { transom: true, glow: 1 }), light(1, 4.7, 0.58, 1.0, { mullions: 1, transom: true, glow: 1 }), light(2, 4.7, 0.36, 1.0, { transom: true, glow: 1 }), light(1, 6.52, 0.56, 0.72, { mullions: 1, glow: 0.8 })] });
    framed(m, { ...style, x0: -B, x1: B, y0: high, y1: peak, uprights: [0], rails: [], head: false, sill: false, top: (x) => pitchedTop(bay, 0, x) - 0.12, pins: false, worn: 0, corner: 0.14 });
    for (const e of [-1, 1]) {
        m.frame(bx + e * B, 0, out, (e * Math.PI) / 2);
        framed(m, { ...style, x0: e > 0 ? 0 : -1.6, x1: e > 0 ? 1.6 : 0, y0: one + 0.18, y1: high, uprights: [], rails: [3.86, 5.5], corner: 0.2, worn: 0, pins: false });
    }
    m.frame(bx, 0, out, 0);
    for (let i = 0; i < 4; i++) board(m, -B, one + 0.19, -0.1 - i * 0.2, B, one + 0.19, -0.1 - i * 0.2, 0.19, 0.03, oak, 0, 0, -1);
    m.frame(bx, 0, out, -Math.PI / 2);
    // Its roof runs back into the main slope and stops where it meets it.
    shingleRoof(m, bay, hex(0x7a6856), { wide: 0.15, show: 0.19, barge: hex(0x5f4f3e), tails: false, clip: (x, z) => pitchedTop(bay, x, z) < pitchedTop(roof, bx - z, out + x) - 0.16 });
    m.frame(0, 0, 0, 0);
    shingleRoof(m, roof, hex(0x7a6856), { wide: 0.16, show: 0.21, barge: hex(0x5f4f3e), moss: 0.5, clip: (x, z) => Math.abs(x - bx) < B + 0.1 && z > 1.2 && pitchedTop(bay, z - out, bx - x) > pitchedTop(roof, x, z) + 0.2 });
    list.push(stack(m, -4.1, -0.9, 7.4, 11.35, 1.05, 0.85, stone, "smoke_0"));
    list.push(stack(m, 4.6, 0.75, 7.6, 11.1, 0.85, 0.75, stone, "smoke_1"));
    m.frame(0, 0, F, 0);
    lantern(m, 0.98, 2.45, 0.05, list, "lamp_0");
    m.frame(0, 0, 0, 0);
    m.settle(0.09, 11);
    const root = shaded(m, "inn", { radius: 2.2 });
    marker(root, list);
    console.log("inn", m.triangles());
    return root;
}

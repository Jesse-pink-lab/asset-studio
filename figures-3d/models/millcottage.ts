// The miller's cottage: rubble walls from the same quarry as the mill, under a half-hipped thatch with a patterned ridge.
import { Object3D } from "three";
import { hex, Model } from "./lib/kit";
import { Anchor, marker } from "./lib/house";
import { ashlar, beam, daub, gap, log, plate, shaded } from "./lib/build";
import { hipEnd, rafterTails, Skin, straw, thatched } from "./lib/roof";
import { door, firewood, Hole, lid, sooty, stoneStorey, window } from "./lib/walls";

export default function bake(): Object3D {
    const m = new Model(61), list: Anchor[] = [];
    const W = 7.9, D = 5.5, top = 2.5, stone = hex(0xaba08c), oak = hex(0x857460), wash = hex(0xdccfb2), doorAt = gap(0.65, 1.08, 1.06, 2.16);
    const roof = new Skin({
        left: hipEnd(-W / 2 - 0.42, -2.95, 6.0, 4.3), right: hipEnd(W / 2 + 0.42, 2.95, 6.05, 4.3), front: 3.36, back: -3.42, eaveFront: 2.3, eaveBack: 2.2, ridge: 6.15, ridgeZ: 0,
        thick: 0.34, sag: 0.1, seed: 61.4, round: 0, flare: 0.14, brows: [],
    });
    const holes: Hole[] = [
        { side: 0, at: doorAt }, { side: 0, at: gap(-2.2, 1.4, 0.92, 0.86), window: { mullions: 1, bars: 0, glow: 0.9, shutter: "half" } }, { side: 0, at: gap(2.75, 1.4, 0.84, 0.8), window: { bars: 4, glow: 0.8 } },
        { side: 2, at: gap(1.3, 1.42, 0.72, 0.66), window: { bars: 3 } }, { side: 1, at: gap(-1.0, 1.44, 0.74, 0.7), window: { bars: 3, shutter: "half" } }, { side: 3, at: gap(0.6, 1.44, 0.7, 0.66), window: { bars: 3 } },
    ];
    stoneStorey(m, W, D, -0.6, top, 0.5, stone, holes, { foot: 0, frame: oak });
    m.frame(0, 0, D / 2, 0);
    door(m, doorAt.x, 0.12, 0.86, 1.86, -0.18, oak, { leaf: hex(0x75664f), glow: 0.6 });
    ashlar(m, doorAt.x, 0.05, -0.1, 1.06, 0.16, 0.5, stone, "ft", { plain: true, round: 0.03 });
    ashlar(m, doorAt.x, -0.03, 0.34, 1.5, 0.16, 0.5, stone, "ftlr", { plain: true, round: 0.035 });
    // The gables stand on the walls in timber, tucked under the half hips.
    for (const side of [1, 3]) {
        const turn = side * Math.PI * 0.5, at = side === 1 ? W / 2 : -W / 2, sgn = side === 1 ? -1 : 1, under = (x: number): number => roof.top(at, sgn * x) - 0.5, shade = side === 3 ? sooty(0, 4.5, 1.6, 0.65) : undefined;
        m.frame(at - (side === 1 ? 0.05 : -0.05), 0, 0, turn);
        beam(m, -D / 2 + 0.02, top + 0.1, 0.0, D / 2 - 0.02, top + 0.1, 0.0, 0.22, 0.2, oak);
        const posts = [-1.75, -0.55, 0.55, 1.75], edges = [-D / 2 + 0.05, ...posts, D / 2 - 0.05];
        for (const x of posts) beam(m, x, top + 0.18, -0.02, x, under(x) + 0.1, -0.02, 0.17, 0.15, oak, 0, 1, 0, { ends: "" });
        beam(m, -1.95, 3.55, -0.01, 1.95, 3.55, -0.01, 0.15, 0.14, oak);
        for (let i = 0; i < edges.length - 1; i++) {
            const a = edges[i] + (i === 0 ? 0 : 0.07), b = edges[i + 1] - (i === edges.length - 2 ? 0 : 0.07), mid = i === 2, high = Math.max(under(a), under(b));
            if (mid) {
                daub(m, a, b, 2.7, 3.49, -0.04, wash, { worn: 1, shade });
                window(m, 0, 3.92, 0.6, 0.46, 0.04, oak, side === 3 ? { bars: 3, glow: 0.2 } : { bars: 3, shutter: "side" });
            } else {
                daub(m, a, b, 2.7, Math.min(3.49, high), -0.04, wash, { worn: 1, shade, top: under });
                if (high > 3.7) daub(m, a, b, 3.61, high, -0.04, wash, { worn: 0, shade, top: under });
            }
        }
    }
    m.frame(0, 0, -D / 2, Math.PI);
    firewood(m, -3.4, -1.3, 0.0, 1.15, 0.03);
    // Lean-to for tools at the back.
    for (const x of [2.1, 3.7]) log(m, [x, -0.3, 1.3, x, 1.52, 1.3], 0.12, oak, { sides: 7 });
    log(m, [1.9, 1.55, 1.3, 3.95, 1.52, 1.3], 0.12, oak, { sides: 7, ends: "ab" });
    for (let i = 0; i < 9; i++) beam(m, 1.98 + i * 0.235, 2.08, 0.02, 1.98 + i * 0.235, 1.56, 1.52, 0.225, 0.032, hex(0x8e8170), 0, 0.33, 0.94);
    m.frame(0, 0, 0, 0);
    lid(m, W - 0.8, D - 0.8, top);
    const shelf: number[] = [];
    for (const z of [D / 2, D / 2 - 0.5]) for (const x of [-W / 2, W / 2]) shelf.push(x, top, z);
    plate(m, "rubble", 2, 2, shelf, [64, 0, 72, 0, 64, 0.5, 72, 0.5], [stone, stone, stone, stone], false, 0.02);
    thatched(m, roof, { tint: straw, ridge: "rods", soot: 0.6, moss: 0.8, under: 0.65, patched: 0.5 });
    rafterTails(m, roof, 1, -W / 2 + 0.2, W / 2 - 0.2, D / 2, oak);
    rafterTails(m, roof, -1, -W / 2 + 0.2, W / 2 - 0.2, -D / 2, oak);
    list.push({ name: "smoke_0", x: -3.15, y: 5.85, z: 0 });
    m.settle(0.08, 61);
    const root = shaded(m, "millcottage", { radius: 2.2 });
    marker(root, list);
    console.log("millcottage", m.triangles());
    return root;
}

// The clay house: walls of trodden earth a hand and a half thick, limed white every spring, under a thatch that runs down behind over the dairy.
import { Object3D } from "three";
import { hex, Model } from "./lib/kit";
import { Anchor, marker } from "./lib/house";
import { beam, gap, log, plate, quoins, rubble, shaded, wattling } from "./lib/build";
import { gableEnd, rafterTails, Skin, straw, thatched } from "./lib/roof";
import { clayWalls, dark, door, plinth, sooty, staves, window, lid } from "./lib/walls";

export default function bake(): Object3D {
    const m = new Model(59), list: Anchor[] = [];
    // The ridge stands over the front rooms; the outshut behind is only head high.
    const W = 8.2, D = 7.0, foot = 0.34, front = D / 2, top = 2.36, low = 1.5, oak = hex(0x8c7b66), wash = hex(0xece6d8), stone = hex(0xa39a88);
    const roof = new Skin({
        left: gableEnd(-W / 2 - 0.44), right: gableEnd(W / 2 + 0.42), front: 4.12, back: -4.2, eaveFront: 2.06, eaveBack: 1.24, ridge: 6.1, ridgeZ: 0.85,
        thick: 0.36, sag: 0.2, seed: 59.1, round: 0, flare: 0.18, brows: [{ side: 1, x: 0.68, wide: 1.2, back: 0.1, up: 0.2 }],
    });
    m.frame(0, 0, 0, 0);
    plinth(m, W + 0.24, D + 0.24, -0.6, foot, stone, (a, b) => rubble(m, a, b, -0.6, foot, 0, stone, { foot: 0, relief: 1.4 }), () => quoins(m, W + 0.24, D + 0.24, -0.45, foot, stone));
    // Clay to the plate on three sides; behind, the outshut is planked.
    const holes: number[][] = [[0, 0.68, 1.02, foot, foot + 1.86], [0, -1.75, 0.66, 1.18, 1.72], [0, 2.75, 0.62, 1.2, 1.72], [1, -1.4, 0.56, 1.24, 1.74], [3, 1.2, 0.56, 1.24, 1.74]];
    clayWalls(m, W, D, foot, top, { gaps: holes, worn: 2, round: 0.34, batter: 0.15, tint: wash, under: (x, z) => roof.top(x, z) - 0.5 }, 0.42);
    m.frame(0, 0, front, 0);
    door(m, 0.68, foot + 0.02, 0.86, 1.68, -0.2, oak, { straps: true, leaf: hex(0x7c6c58), step: stone, low: 0.3, stepWide: 1.3, frame: true });
    window(m, -1.75, 1.45, 0.5, 0.38, -0.2, oak, { bars: 3, shutter: "half" });
    window(m, 2.75, 1.46, 0.46, 0.36, -0.2, oak, { bars: 3 });
    for (const x of [0.68, -1.75, 2.75]) beam(m, x - (x > 0 && x < 1 ? 0.8 : 0.56), x > 0 && x < 1 ? foot + 1.96 : 1.82, 0.0, x + (x > 0 && x < 1 ? 0.8 : 0.56), x > 0 && x < 1 ? foot + 1.96 : 1.82, 0.0, 0.17, 0.2, oak, 0, 1, 0, { wane: 0.03 });
    // The gables above the clay are wattle and daub in a light frame, black under the ridge.
    for (const side of [1, 3]) {
        const turn = side * Math.PI * 0.5, sgn = side === 1 ? -1 : 1, at = side === 1 ? W / 2 : -W / 2;
        m.frame(at - (side === 1 ? 0.06 : -0.06), 0, 0, turn);
        const under = (x: number): number => roof.top(at, sgn * x) - 0.52, mid = sgn * 0.85, smoke = sooty(mid, 4.9, 2.0, side === 3 ? 0.8 : 0.35);
        const n = 22, pos: number[] = [], uv: number[] = [], col: { r: number; g: number; b: number }[] = [];
        for (let k = 0; k <= 10; k++) for (let i = 0; i <= n; i++) {
            const x = -D / 2 + 0.05 + ((D - 0.1) * i) / n, y0 = Math.min(top - 0.05, under(x)), y = y0 + (Math.max(y0, under(x)) - y0) * (k / 10), c = smoke(x, y);
            pos.push(x, y, 0.012 * Math.sin(x * 2.3 + y * 1.9));
            uv.push(x + 240, y - foot);
            col.push({ r: wash.r * 0.93 * c.r, g: wash.g * 0.92 * c.g, b: wash.b * 0.88 * c.b });
        }
        plate(m, "daub", 11, n + 1, pos, uv, col, false, 0.02);
        const back = -(D / 2 - 1.55) * sgn;
        beam(m, Math.min(back, sgn * (D / 2 - 0.1)), top, 0.03, Math.max(back, sgn * (D / 2 - 0.1)), top, 0.03, 0.2, 0.16, oak);
        for (const x of [mid - 1.45, mid, mid + 1.45]) beam(m, x, top + 0.08, 0.02, x, under(x) + 0.1, 0.02, 0.17, 0.13, oak, 0, 1, 0, { ends: "", tone: (k) => 1 - 0.4 * k });
        beam(m, mid - 1.6, 3.9, 0.035, mid + 1.6, 3.9, 0.035, 0.16, 0.13, oak);
        for (const e of [-1, 1]) beam(m, mid + e * 0.1, 4.95, 0.01, mid + e * 2.2, 2.45, 0.01, 0.15, 0.1, oak, 0, 1, 0, { ends: "" });
        if (side === 3) {
            // Smoke hole: the panels nearest the ridge were never daubed.
            dark(m, mid - 0.5, mid + 0.5, 4.02, 4.62, 0.05, 0.2);
            wattling(m, mid - 0.48, mid + 0.48, 4.02, 4.6, 0.075, hex(0x5d4e3d));
        } else window(m, mid + 0.7, 3.1, 0.5, 0.52, 0.06, oak, { bars: 3, shutter: "side" });
    }
    // Dairy door behind, planked outshut.
    m.frame(0, 0, -D / 2 - 0.02, Math.PI);
    staves(m, -W / 2 + 0.5, W / 2 - 0.5, foot + 0.02, low, 0.13, hex(0x94866f), [gap(-1.2, 0.9, 0.86, 1.4)]);
    door(m, -1.2, foot, 0.74, 1.1, 0.19, oak, { straps: false, low: 0.25, step: stone });
    m.frame(0, 0, 0, 0);
    lid(m, W - 0.5, D - 3.2, top - 0.1);
    thatched(m, roof, { tint: straw, ridge: "rods", soot: 0.35, moss: 0.7, under: 0.8, patched: 1 });
    rafterTails(m, roof, 1, -W / 2 + 0.2, W / 2 - 0.2, front, oak);
    // Two long poles from the hedge shore the wall that has begun to lean.
    for (const x of [-3.2, -2.6]) log(m, [x, -0.1, 5.0, x + 0.06, 2.0, 3.62], 0.13, hex(0x6f6250), { ends: "ab" });
    list.push({ name: "smoke_0", x: -W / 2 - 0.55, y: 4.7, z: 0.85 });
    m.settle(0.12, 59);
    const root = shaded(m, "houseH", { radius: 2.2 });
    marker(root, list);
    console.log("houseH", m.triangles());
    return root;
}

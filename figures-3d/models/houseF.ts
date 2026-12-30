// The forester's house: squared logs on a stone undercroft where the ground falls to the river. Its broad gable faces the lane, and the low roof is held down with poles and field stones.
import { Object3D } from "three";
import { hex, Model } from "./lib/kit";
import { Anchor, marker } from "./lib/house";
import { beam, board, gap, hewn, log, plate, shaded, times } from "./lib/build";
import { Pitched, pitchedTop, shingleRoof } from "./lib/roof";
import { dark, door, firewood, ladder, logwork, stoneStorey, window } from "./lib/walls";

export default function bake(): Object3D {
    const m = new Model(43), list: Anchor[] = [];
    const W = 8.0, D = 6.0, F = D / 2, base = 0.55, top = 2.95, stone = hex(0xa89d8a), pine = hex(0x8d7c68), oak = hex(0x7a6a57);
    // Laid in a turned frame: the roof's x is the house's z, its z the house's -x.
    const roof: Pitched = { x0: -F - 0.6, x1: F + 1.15, front: 5.15, back: -4.95, eaveFront: 2.62, eaveBack: 2.72, ridge: 5.35, ridgeZ: 0, sag: 0.1, seed: 43.8 };
    const over = (x: number, z: number): number => pitchedTop(roof, z, -x);
    stoneStorey(m, W + 0.16, D + 0.16, -2.3, base, 0.45, stone, [{ side: 3, at: gap(0.7, -0.68, 1.0, 1.5, true) }], { frame: oak, relief: 1.1 });
    // Flat top of the undercroft, a hand wider than the logs.
    const cap = times(stone, 0.85), a = W / 2 + 0.075, b = D / 2 + 0.075;
    plate(m, "rubble", 2, 2, [-a, base, b, a, base, b, -a, base, -b, a, base, -b], [64, 0, 72, 0, 64, 6, 72, 6], [cap, cap, cap, cap], false, 0.02);
    m.frame(-W / 2 - 0.08, 0, 0, -Math.PI / 2);
    dark(m, 0.1, 1.3, -1.5, 0.2, -0.42, 0);
    for (let i = 0; i < 4; i++) board(m, 0.34 + i * 0.25, -1.43, -0.24, 0.34 + i * 0.25, i === 0 || i === 3 ? -0.25 : -0.02, -0.24, 0.24, 0.04, oak);
    m.frame(0, 0, 0, 0);
    logwork(m, W, D, base, top, 0.28, pine, [
        [0, 0.67, 1.14, base, base + 1.86], [0, -2.55, 0.74, 1.4, 2.14], [0, -1.55, 0.74, 1.4, 2.14], [0, 2.75, 0.78, 1.4, 2.14], [0, 0, 0.62, 3.45, 4.05],
        [2, -1.6, 0.74, 1.4, 2.0], [2, 0, 0.5, 3.6, 4.05], [1, 1.0, 0.74, 1.4, 2.06], [3, -0.6, 0.74, 1.4, 2.06],
    ], (x) => over(x, F) - 0.24, { facing: true, squared: true, past: 0.2 });
    m.frame(0, 0, F, 0);
    door(m, 0.67, base + 0.02, 0.86, 1.72, 0.05, oak, { straps: true, leaf: hex(0x6b5b47), step: stone, low: 0.5, stepWide: 1.5 });
    window(m, -2.55, 1.77, 0.56, 0.56, 0.03, oak, { bars: 3, glow: 0.9 });
    window(m, -1.55, 1.77, 0.56, 0.56, 0.03, oak, { bars: 3, glow: 0.9, shutter: "side" });
    window(m, 2.75, 1.77, 0.6, 0.56, 0.03, oak, { bars: 3, shutter: "side", glow: 0.7 });
    window(m, 0, 3.75, 0.44, 0.42, 0.03, oak, { bars: 2, shutter: "side", glow: 0.3 });
    // A board under the first logs of the loft throws the drip clear of the wall.
    for (let i = 0; i < 5; i++) board(m, -W / 2 - 0.1 + i * 1.66, top + 0.12, 0.17, -W / 2 - 0.1 + (i + 1) * 1.66, top + 0.12, 0.17, 0.34, 0.03, pine, 0, 0.45, 0.9);
    m.frame(0, 0, -F, Math.PI);
    window(m, -1.6, 1.7, 0.56, 0.42, 0.03, oak, { bars: 3 });
    dark(m, -0.25, 0.25, 3.6, 4.05, -0.1, 0.15);
    firewood(m, 0.3, 3.5, 0.0, 1.4, 0.1);
    m.frame(W / 2, 0, 0, Math.PI / 2);
    window(m, 1.0, 1.73, 0.56, 0.48, 0.03, oak, { bars: 3, shutter: "side" });
    ladder(m, -2.6, 2.3, 0.16, 2.3, 0.16, 0.36, hex(0x84745f), true);
    m.frame(-W / 2, 0, 0, -Math.PI / 2);
    window(m, -0.6, 1.73, 0.56, 0.48, 0.03, oak, { bars: 3, shutter: "top" });
    m.frame(0, 0, 0, 0);
    // Purlins run out under the verge on stepped log ends.
    for (const x of [0, 1.95, -1.95, W / 2 - 0.1, -W / 2 + 0.1]) {
        const y = over(x, F) - 0.2;
        log(m, [x, y, roof.x0 + 0.15, x, y - 0.01, 0, x, y, roof.x1 - 0.14], 0.22, pine, { ends: "ab" });
        if (x !== 0) hewn(m, [x, y - 0.21, F - 0.3, x, y - 0.21, F + 0.62], 0.2, 0.2, pine, 1, 0, 0, { ends: "b", step: 9 });
        if (Math.abs(x) > 3) hewn(m, [x, y - 0.42, F - 0.3, x, y - 0.42, F + 0.36], 0.2, 0.2, pine, 1, 0, 0, { ends: "b", step: 9 });
    }
    // Eave posts on the lane side, where the roof reaches out over the woodcutter's bench.
    for (const z of [-2.2, 0.4, 2.9]) {
        beam(m, 4.72, -0.3, z, 4.72, over(4.72, z) - 0.1, z, 0.15, 0.15, oak, 1, 0, 0, { ends: "" });
        beam(m, 4.05, over(4.05, z) - 0.42, z, 4.72, over(4.72, z) - 0.2, z, 0.1, 0.12, oak, 0, 1, 0, { ends: "" });
    }
    log(m, [4.72, over(4.72, -3.2) - 0.16, -3.2, 4.72, over(4.72, 3.6) - 0.16, 3.6], 0.15, pine, { ends: "ab" });
    m.frame(0, 0, 0, -Math.PI / 2);
    shingleRoof(m, roof, hex(0x7a6b5c), { wide: 0.2, show: 0.3, thick: 0.024, barge: hex(0x6d5f4e), moss: 0.9, stones: true, tails: false, soot: (x, z) => Math.max(0, 1 - Math.hypot(x - F - 0.6, z) / 1.8) * 0.45 });
    m.frame(0, 0, 0, 0);
    list.push({ name: "smoke_0", x: 0, y: 4.55, z: -F - 0.75 });
    m.settle(0.07, 43);
    const root = shaded(m, "houseF", { radius: 2.2, ground: false });
    marker(root, list);
    console.log("houseF", m.triangles());
    return root;
}

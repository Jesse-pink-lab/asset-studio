// Boulders in and beside the river and a few in the meadows. World coordinates.
import { Object3D } from "three";
import { groundHeight, pathWear, riverDistance, riverHalf } from "../src/world/height";
import { riverRocks, sites } from "../src/world/layout";
import { hash2 } from "../src/world/noise";
import { hex, Model } from "./lib/kit";
import { STONES } from "./lib/stones";

export default function bake(): Object3D {
    const m = new Model(111);
    const shapes = STONES;
    const r = m.rng;
    const grey = hex(0x867e70), brown = hex(0x7c6d58);
    const drop = (x: number, y: number, z: number, d: number, look: string): void => {
        m.place(look, shapes[r.int(shapes.length)], x, y, z, d * r.range(0.9, 1.35), d * r.range(0.62, 0.85), d * r.range(0.85, 1.2), r.chance(0.6) ? grey : brown, r.next() * 6.28);
    };
    for (const q of riverRocks) {
        drop(q[0], -0.55 - q[2] * 0.12, q[1], q[2] * 1.9, "wetstone");
        for (let k = 0; k < 4; k++) drop(q[0] + r.spread(1.5), -0.75, q[1] + r.spread(1.5), q[2] * r.range(0.4, 0.8), "wetstone");
    }
    for (let i = 0; i < 2600; i++) {
        const x = (hash2(i, 1) - 0.5) * 210 + 10, z = (hash2(i, 2) - 0.5) * 230;
        const d = riverDistance(x, z) - riverHalf();
        const bank = d > -1.6 && d < 1.5;
        if (!bank && hash2(i, 3) > 0.028) continue;
        if (pathWear(x, z) > 0.1) continue;
        let near = false;
        for (const q of sites) if (Math.hypot(x - q.x, z - q.z) < q.pad) near = true;
        if (near || (x < -5 && x > -22 && Math.abs(z - 6) < 2.6)) continue;
        const size = bank ? 0.16 + 0.5 * Math.pow(hash2(i, 4), 2.4) : 0.3 + 0.9 * hash2(i, 4) ** 2;
        drop(x, groundHeight(x, z) - size * 0.25, z, size, "wetstone");
    }
    const root = m.finish("rocks", undefined);
    console.log("rocks", m.triangles());
    return root;
}

// Roads for the ground shader. R: metres from the middle of the nearest road, -3..3. GB: the way to its right-hand side. A: loose stones, which gather at the edges.
import { DataTexture } from "three";
import { pathWear } from "../src/world/height";
import { clamp, noise2, smooth } from "../src/world/noise";
import { nearestLane } from "./lane";

export default function bake(): DataTexture {
    const n = 1024, span = 256, px = new Uint8Array(n * n * 4);
    for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
        const x = ((i + 0.5) / n - 0.5) * span, z = ((j + 0.5) / n - 0.5) * span, l = nearestLane(x, z), wear = pathWear(x, z), o = (j * n + i) * 4;
        const edge = smooth(0.1, 0.34, wear) * smooth(0.95, 0.6, wear), stones = clamp(edge * (0.62 + 0.75 * noise2(x / 2.4 + 3, z / 2.4)) + 0.32 * smooth(0.25, 0.8, noise2(x / 5 - 9, z / 5)) * wear, 0, 1);
        px[o] = Math.round(clamp((l === undefined ? 3 : l.off) / 6 + 0.5, 0, 1) * 255);
        px[o + 1] = Math.round(((l === undefined ? 0 : l.sx) * 0.5 + 0.5) * 255);
        px[o + 2] = Math.round(((l === undefined ? 0 : l.sz) * 0.5 + 0.5) * 255);
        px[o + 3] = Math.round(stones * 255);
    }
    return new DataTexture(px, n, n);
}

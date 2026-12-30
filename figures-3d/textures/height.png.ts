// RG: ground height, 16 bits over -4..60 m. B: how short the grass is kept. A: distance from the river, 0..40 m.
import { DataTexture } from "three";
import { clamp } from "../src/world/noise";
import { groundHeight, riverDistance, riverHalf } from "../src/world/height";
import { tended } from "../src/world/landuse";

export default function bake(): DataTexture {
    const n = 1024, span = 256;
    const px = new Uint8Array(n * n * 4);
    for (let j = 0; j < n; j++) {
        for (let i = 0; i < n; i++) {
            const x = ((i + 0.5) / n - 0.5) * span, z = ((j + 0.5) / n - 0.5) * span;
            const h = Math.round(clamp((groundHeight(x, z) + 4) / 64, 0, 1) * 65535);
            const o = (j * n + i) * 4;
            px[o] = Math.floor(h / 256);
            px[o + 1] = h % 256;
            px[o + 2] = Math.round(tended(x, z) * 255);
            px[o + 3] = Math.round(clamp((riverDistance(x, z) - riverHalf()) / 40, 0, 1) * 255);
        }
    }
    return new DataTexture(px, n, n);
}

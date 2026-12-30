// R: worn paths, yards and stubble. G: wet bank and river bed. B: tilled soil. A: how thick the grass grows.
// Bake again after moving paths, fields or houses: clay bake textures/ground.png.ts (and lanes, floor, height, models/terrain.ts, models/planting.ts).
import { DataTexture } from "three";
import { clamp, noise2, smooth } from "../src/world/noise";
import { BRIDGE, RACE } from "../src/world/layout";
import { fieldBlend, fieldKind, pathWear, riverDistance, riverHalf, siteCover } from "../src/world/height";
import { cellOf, solid } from "../models/lib/footprint";
import { nearestLane } from "./lane";

export default function bake(): DataTexture {
    const n = 1024, span = 256;
    const px = new Uint8Array(n * n * 4);
    for (let j = 0; j < n; j++) {
        for (let i = 0; i < n; i++) {
            const x = ((i + 0.5) / n - 0.5) * span, z = ((j + 0.5) / n - 0.5) * span;
            const kind = fieldKind(x, z), b = fieldBlend(), cover = siteCover(x, z);
            // Floors under a roof are bare earth.
            const at = cellOf(x, z), roofed = at >= 0 && (solid[at] === 1 || solid[at] === 3);
            const wear = Math.max(pathWear(x, z), kind === 4 ? 0.9 * b : 0, roofed ? 0.8 : 0);
            const d = riverDistance(x, z) - riverHalf() * (1 + 0.09 * noise2(x / 4.5 + 5, z / 4.5));
            const wob = 1.1 * noise2(x / 2.3, z / 2.3) + 0.5 * noise2(x / 0.8, z / 0.8);
            const bank = smooth(2.3, 0.35, d + wob);
            const soil = kind === 1 ? 0.62 * b : kind === 2 ? b : kind === 3 ? 0.85 * b : 0;
            // Grass creeps into a path in tongues and tufts, and keeps the crown of the road between the wheels outside the village.
            const tongue = 0.17 * noise2(x / 1.7 + 4, z / 1.7) + 0.13 * noise2(x / 0.62, z / 0.62 + 9);
            let grass = 1 - smooth(0.12, 0.62, wear + tongue * smooth(0.02, 0.2, wear));
            const lane = nearestLane(x, z);
            if (lane !== undefined && lane.rural > 0) grass = Math.max(grass, 0.62 * lane.rural * smooth(0.42, 0.16, Math.abs(lane.off + 0.12 * noise2(x / 1.3, z / 1.3))) * smooth(-0.35, 0.3, noise2(x / 3.1, z / 3.1 + 2)));
            grass *= 1 - smooth(1.3, 0.1, d + wob * 0.6);
            grass *= 1 - smooth(0.05, 0.4, soil);
            if (kind === 4) grass *= 1 - b;
            // Round the houses it is grazed and trodden thin, more so in some corners than in others.
            grass *= 1 - smooth(0.4, 0.95, cover) * clamp(0.62 + 0.5 * noise2(x / 2.6 + 8, z / 2.6), 0.15, 1);
            if (Math.abs(x - BRIDGE.x) < BRIDGE.half + 0.4 && Math.abs(z - BRIDGE.z) < BRIDGE.width * 0.5 + 0.4) grass = 0;
            if (x > RACE.x0 - 1.4 && x < RACE.x1 + 1 && Math.abs(z - RACE.z) < RACE.half + 0.75) grass = 0;
            if (roofed) grass = 0;
            const o = (j * n + i) * 4;
            px[o] = Math.round(wear * 255);
            px[o + 1] = Math.round(bank * 255);
            px[o + 2] = Math.round(soil * 255);
            px[o + 3] = Math.round(clamp(grass, 0, 1) * 255);
        }
    }
    return new DataTexture(px, n, n);
}

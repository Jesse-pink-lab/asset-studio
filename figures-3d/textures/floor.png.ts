// What lies on the ground. R: fallen leaves under trees. G: straw. B: damp hollows where water stands. A: how deep wheels have cut.
import { DataTexture } from "three";
import { fieldBlend, fieldKind, pathWear } from "../src/world/height";
import { BRIDGE, site, stalls, WELL } from "../src/world/layout";
import { clamp, noise2, smooth } from "../src/world/noise";
import { trees } from "../src/world/planting";
import { kinds } from "../src/world/species";
import { nearestLane } from "./lane";

export default function bake(): DataTexture {
    const n = 1024, span = 256, px = new Uint8Array(n * n * 4), leaves = new Float32Array(n * n);
    for (const t of trees) {
        const k = kinds[t.kind];
        if (k.trunk === 0 || Math.abs(t.x) > 134 || Math.abs(t.z) > 134) continue;
        const r = k.wide * t.wide * 0.86, gi = (t.x / span + 0.5) * n, gj = (t.z / span + 0.5) * n, gr = (r / span) * n;
        for (let j = Math.max(0, Math.floor(gj - gr)); j <= Math.min(n - 1, Math.ceil(gj + gr)); j++) for (let i = Math.max(0, Math.floor(gi - gr)); i <= Math.min(n - 1, Math.ceil(gi + gr)); i++) {
            const d = Math.hypot(i - gi, j - gj) / gr;
            if (d < 1) leaves[j * n + i] = Math.max(leaves[j * n + i], (1 - d * d) * (t.turning ? 1 : 0.72));
        }
    }
    // Straw: x, z, radius, amount. Stalls, stables, stacks, the granary door and the thresher's corner.
    const heaps: number[][] = [[66.5, 17.5, 4.5, 1], [70, 13.6, 4, 1], [68.5, 21.5, 4, 1], [-60, 45, 4.5, 1], [50.8, 5.4, 3.5, 0.9], [64.8, 4.2, 5, 0.8], [26.5, -27.5, 5, 0.6]];
    for (const s of stalls) heaps.push([s.x, s.z, 3.4, 0.7]);
    for (const [id, r, a] of [["barn", 9.5, 0.9], ["granary", 6.5, 0.8], ["mill", 8.5, 0.35], ["inn", 9, 0.3], ["smithy", 6, 0.2]] as [string, number, number][]) heaps.push([site(id).x, site(id).z, r, a]);
    // Water gathers by the well, the trough, the bridge ends and the race.
    const wells: number[][] = [[WELL.x, WELL.z, 3.4, 0.9], [64.8, 4.2, 3.2, 0.9], [BRIDGE.x - 13.6, BRIDGE.z, 2.6, 0.7], [BRIDGE.x + 13.6, BRIDGE.z + 0.6, 2.6, 0.7], [-26, 3.5, 3, 0.7], [29.5, 0.4, 2.2, 0.6]];
    const blob = (list: number[][], x: number, z: number): number => {
        let v = 0;
        for (const q of list) v = Math.max(v, q[3] * smooth(q[2], q[2] * 0.25, Math.hypot(x - q[0], z - q[1])));
        return v;
    };
    for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
        const x = ((i + 0.5) / n - 0.5) * span, z = ((j + 0.5) / n - 0.5) * span, o = (j * n + i) * 4, l = nearestLane(x, z), wear = pathWear(x, z);
        const kind = fieldKind(x, z), b = fieldBlend(), n1 = noise2(x / 5.4 + 2, z / 5.4), n2 = noise2(x / 1.9, z / 1.9 + 6), n3 = noise2(x / 9 + 30, z / 9);
        const straw = kind === 4 ? 0.75 * b : blob(heaps, x, z) * clamp(0.65 + 0.5 * n1 + 0.4 * n2, 0, 1.1);
        const ruts = l === undefined ? 0 : l.carts * smooth(l.half + 0.35, l.half - 0.15, Math.abs(l.off)) * clamp(0.72 + 0.5 * n3, 0.25, 1);
        // Hollows on worn ground, deepest where the carts go.
        const damp = wear * clamp(smooth(0.1, 0.62, n1) * (0.42 + 0.5 * ruts) + 0.2 * smooth(0.2, 0.7, n2) * ruts, 0, 1) * smooth(-0.35, 0.25, noise2(x / 23, z / 23 + 4));
        px[o] = Math.round(clamp(leaves[j * n + i] * (0.75 + 0.5 * n2), 0, 1) * 255);
        px[o + 1] = Math.round(clamp(straw, 0, 1) * 255);
        px[o + 2] = Math.round(clamp(Math.max(damp, blob(wells, x, z) * clamp(0.75 + 0.5 * n2, 0, 1)) * (kind === 4 ? 0 : 1), 0, 1) * 255);
        px[o + 3] = Math.round(ruts * 255);
    }
    return new DataTexture(px, n, n);
}

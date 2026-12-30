// Finds the road that runs past a spot, for the ground maps.
import { clamp, smooth } from "../src/world/noise";
import { paths, SQUARE } from "../src/world/layout";

export type Lane = { /** Metres from the middle, positive to the right of the way it runs. */ off: number; /** Unit vector pointing to that right-hand side. */ sx: number; sz: number; half: number; /** 1 where carts go, less where only feet do. */ carts: number; /** 1 out in the country, 0 in the village. */ rural: number };
const carts: Record<string, number> = { millroad: 1, bridgeEast: 1, riverside: 0.9, east: 1, barn: 0.85, smithy: 0.5, chapel: 0.45, granary: 0.35, north: 0.25 };

export function nearestLane(x: number, z: number): Lane | undefined {
    let best = 1e9;
    let found: Lane | undefined;
    for (const p of paths) {
        const half = p.width * 0.5, use = carts[p.name] ?? 0;
        for (let i = 0; i < p.points.length - 1; i++) {
            const a = p.points[i], b = p.points[i + 1], dx = b.x - a.x, dz = b.z - a.z, len = Math.hypot(dx, dz);
            const t = clamp(((x - a.x) * dx + (z - a.z) * dz) / (len * len), 0, 1), ex = x - a.x - dx * t, ez = z - a.z - dz * t, d = Math.hypot(ex, ez);
            // Busy roads win where two meet.
            const score = d - half * 0.5 - use * 0.6;
            if (d > half + 2.5 || score > best) continue;
            best = score;
            const sx = -dz / len, sz = dx / len;
            const ends = Math.min(i === 0 && t <= 0 ? 0 : 1, i === p.points.length - 2 && t >= 1 ? 0 : 1);
            found = { off: ex * sx + ez * sz, sx, sz, half, carts: use * ends * (0.6 + 0.4 * smooth(4, 8.5, Math.hypot(x - SQUARE.x, z - SQUARE.z))), rural: use > 0.8 ? smooth(38, 62, Math.hypot(x - 14, z + 8)) : 0 };
        }
    }
    return found;
}

// What grows where, for the tree planting and for the colour of distant ground.
import { clamp, fbm2, noise2, smooth } from "./noise";
import { CASTLE, fields, paths, sites, SQUARE } from "./layout";
import { riverDistance, riverHalf } from "./height";

/** 0 open ground .. 1 closed woodland. */
export function forestDensity(x: number, z: number): number {
    const r = Math.hypot(x - 8, (z + 8) * 1.05);
    if (r < 60) return 0;
    const d = riverDistance(x, z) - riverHalf();
    // Clearings and bays at two scales, and a ragged edge.
    const n = fbm2(x / 88 + 40, z / 88 + 12, 4) + 0.1 * noise2(x / 19 + 3, z / 19) + 0.05 * noise2(x / 7, z / 7 + 5);
    // Woods close in behind the village, thinner toward the fields in the east.
    const north = smooth(-84, -150, z);
    const west = smooth(-66, -112, x);
    const east = smooth(130, 240, x) * 0.5;
    const south = smooth(118, 190, z) * 0.7;
    let f = Math.max(north, west, east, south) * smooth(-0.34, 0.2, n + 0.18 * north);
    f = Math.max(f, smooth(190, 420, r) * smooth(-0.12, 0.22, n));
    // Copses among the fields.
    f = Math.max(f, 0.8 * smooth(0.52, 0.66, noise2(x / 34 + 71, z / 34 - 23)) * smooth(78, 104, r));
    f *= smooth(3, 16, d) * smooth(62, 96, r);
    for (const q of fields) {
        const e = Math.hypot(x - q.x, z - q.z) - Math.hypot(q.w, q.d) * 0.5;
        f *= smooth(-2, 9, e);
    }
    f *= smooth(CASTLE.r * 0.62, CASTLE.r * 0.95, Math.hypot(x - CASTLE.x, z - CASTLE.z));
    return f;
}

type Taste = { id: string; /** Share on the valley floor, on the slopes and high up. */ low: number; mid: number; high: number; /** How much it likes wet ground, wood edges and steep rock. */ wet: number; edge: number; rock: number };
const tastes: Taste[] = [
    { id: "oak", low: 1.0, mid: 0.5, high: 0, wet: -0.5, edge: 0.4, rock: -0.5 },
    { id: "oak2", low: 0.9, mid: 0.5, high: 0, wet: -0.4, edge: -0.4, rock: -0.5 },
    { id: "ash", low: 0.65, mid: 0.4, high: 0, wet: 0.6, edge: 0.1, rock: 0 },
    { id: "lime", low: 0.55, mid: 0.35, high: 0, wet: 0, edge: 0, rock: -0.5 },
    { id: "beech", low: 0.6, mid: 1.3, high: 0.3, wet: -0.7, edge: -0.3, rock: -0.2 },
    { id: "birch", low: 0.2, mid: 0.2, high: 0.25, wet: 0.2, edge: 2.2, rock: 1.2 },
    { id: "alder", low: 0.04, mid: 0, high: 0, wet: 60, edge: 0, rock: -1 },
    { id: "spruce", low: 0.06, mid: 0.95, high: 2.2, wet: 0, edge: -0.5, rock: 0.2 },
    { id: "spruce2", low: 0.05, mid: 0.6, high: 1.6, wet: 0.3, edge: 0.2, rock: 0.4 },
    { id: "fir", low: 0.08, mid: 0.7, high: 1.1, wet: 0, edge: 0, rock: 0 },
    { id: "pine", low: 0.03, mid: 0.16, high: 0.5, wet: -0.8, edge: 0.3, rock: 5 },
    { id: "haw", low: 0.02, mid: 0, high: 0, wet: -0.5, edge: 26, rock: 0 },
    { id: "hazel", low: 0.04, mid: 0.02, high: 0, wet: 0.5, edge: 18, rock: 0 },
    { id: "snag", low: 0.02, mid: 0.03, high: 0.05, wet: 0.5, edge: 0, rock: 0.5 },
];
/** The tree that takes a spot. Kinds keep company in patches of fifty metres or so and follow height, water and rock. `chance` runs 0..1. */
export function treeFor(x: number, z: number, high: number, steep: number, density: number, chance: number): string {
    const wet = smooth(26, 4, riverDistance(x, z) - riverHalf()) * smooth(20, 8, high), edge = smooth(0.5, 0.08, density), rock = smooth(0.55, 0.95, steep);
    const up = clamp((high - 8 + 7 * noise2(x / 60, z / 60 + 9)) / 30, 0, 2), share: number[] = [];
    let sum = 0;
    for (let i = 0; i < tastes.length; i++) {
        const t = tastes[i], base = up < 1 ? t.low + (t.mid - t.low) * up : t.mid + (t.high - t.mid) * (up - 1);
        const w = Math.max(0, base * (1 + t.wet * wet) * (1 + t.edge * edge) * (1 + t.rock * rock)) * Math.exp(2.3 * noise2(x / 47 + i * 17.3, z / 47 - i * 9.1));
        share.push(w);
        sum += w;
    }
    let c = chance * sum;
    for (let i = 0; i < tastes.length; i++) {
        c -= share[i];
        if (c <= 0) return tastes[i].id;
    }
    return "oak";
}

const pasture: number[][] = [[-33, 21], [-34.5, 31], [-37, 42], [-44, 56], [-58, 62], [-74, 54], [-80, 40], [-78, 24], [-41.5, 11.2], [-36, 13.5]];
function within(poly: number[][], x: number, z: number): boolean {
    let inside = false;
    for (let i = 0; i < poly.length; i++) {
        const a = poly[i], b = poly[(i + poly.length - 1) % poly.length];
        if (a[1] > z !== b[1] > z && x < ((b[0] - a[0]) * (z - a[1])) / (b[1] - a[1]) + a[0]) inside = !inside;
    }
    return inside;
}
/** How short the grass is kept. 0 long meadow .. 1 cropped: round the houses, beside the roads, on the green and where sheep graze. */
export function tended(x: number, z: number): number {
    let t = within(pasture, x, z) ? 0.8 : 0;
    for (const s of sites) t = Math.max(t, 0.92 * smooth(s.pad + 5.5, s.pad - 0.5, Math.hypot(x - s.x, z - s.z)));
    t = Math.max(t, 0.95 * smooth(SQUARE.r + 6.5, SQUARE.r + 0.5, Math.hypot(x - SQUARE.x, z - SQUARE.z)));
    for (const p of paths) for (let i = 0; i < p.points.length - 1; i++) {
        const a = p.points[i], b = p.points[i + 1], dx = b.x - a.x, dz = b.z - a.z, k = clamp(((x - a.x) * dx + (z - a.z) * dz) / (dx * dx + dz * dz), 0, 1);
        t = Math.max(t, 0.85 * smooth(p.width * 0.5 + 1.9, p.width * 0.5 + 0.3, Math.hypot(x - a.x - dx * k, z - a.z - dz * k)));
    }
    return clamp(t * (1 + 0.35 * noise2(x / 3.7, z / 3.7 + 11)) - 0.12 * smooth(0.1, 0.6, noise2(x / 1.4 + 5, z / 1.4)), 0, 1);
}

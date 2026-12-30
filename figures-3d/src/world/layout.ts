// Where everything stands. Metres. +X right, +Z toward the opening camera, +Y up. Water sits at y = 0.

export type RiverPoint = { x: number; z: number; w: number };
export type Point = { x: number; z: number };
export type PathLine = { name: string; width: number; wear: number; points: Point[] };
export type Site = { id: string; x: number; z: number; ry: number; pad: number; lift: number };

const riverControl: RiverPoint[] = [
    { x: -92, z: -330, w: 8 },
    { x: -60, z: -240, w: 8 },
    { x: -38, z: -165, w: 8 },
    { x: -18, z: -108, w: 8.5 },
    { x: 0, z: -68, w: 9.5 },
    { x: 4.5, z: -42, w: 10.5 },
    { x: 2.5, z: -22, w: 12.4 },
    { x: -1.5, z: -4, w: 12.5 },
    { x: -2.5, z: 10, w: 14 },
    { x: 0.5, z: 25, w: 12.5 },
    { x: 8, z: 40, w: 12 },
    { x: 23, z: 55, w: 13 },
    { x: 53, z: 69, w: 14 },
    { x: 104, z: 80, w: 15 },
    { x: 180, z: 88, w: 17 },
    { x: 330, z: 96, w: 20 },
];

function catmull(a: number, b: number, c: number, d: number, t: number): number {
    const t2 = t * t, t3 = t2 * t;
    return 0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t2 + (3 * b - a - 3 * c + d) * t3);
}

function sampleRiver(): RiverPoint[] {
    const out: RiverPoint[] = [];
    const n = riverControl.length;
    for (let i = 0; i < n - 1; i++) {
        const p0 = riverControl[Math.max(0, i - 1)], p1 = riverControl[i], p2 = riverControl[i + 1], p3 = riverControl[Math.min(n - 1, i + 2)];
        const steps = Math.max(4, Math.round(Math.hypot(p2.x - p1.x, p2.z - p1.z) / 3));
        for (let k = 0; k < steps; k++) {
            const t = k / steps;
            out.push({
                x: catmull(p0.x, p1.x, p2.x, p3.x, t),
                z: catmull(p0.z, p1.z, p2.z, p3.z, t),
                w: catmull(p0.w, p1.w, p2.w, p3.w, t),
            });
        }
    }
    const last = riverControl[n - 1];
    out.push({ x: last.x, z: last.z, w: last.w });
    return out;
}

/** River centre line, a point about every three metres, running downstream. */
export const river: RiverPoint[] = sampleRiver();

export const BRIDGE = { x: 2.5, z: -22, half: 11.2, width: 3.6, crown: 3.25, foot: 1.62, ry: 0 };

export const MILL = { x: -17.5, z: 0, w: 10, d: 8.4, floor: 1.55 };
/** The overshot wheel turns on an axle along Z, in front of the south wall. */
export const WHEEL = { x: -16.2, y: 3.02, z: 5.95, radius: 2.62, width: 1.25, buckets: 24, rpm: 6.2 };
/** Millstones, measured from the wheel's axle in plan: X offset, and Z in the mill's own frame. */
export const STONES = { x: 1.03, z: 0.27, y: 2.21 };
/** Upright shaft: Z and height in the mill's frame. */
export const SHAFT = { z: 1.13, y: 2.55 };
export const FLUME = { x0: -58, z0: 5.0, y0: 6.55, x1: WHEEL.x - 0.45, z1: WHEEL.z, y1: WHEEL.y + WHEEL.radius + 0.34, width: 0.92 };
/** Stone channel that carries the spent water to the river. */
export const RACE = { x0: -20.6, x1: -7.4, z: WHEEL.z, half: 1.12, water: 0.14 };

export const sites: Site[] = [
    { id: "mill", x: MILL.x, z: MILL.z, ry: 0, pad: 8.5, lift: 0 },
    { id: "millcottage", x: -35.5, z: -10, ry: 0.42, pad: 6.5, lift: 0 },
    { id: "granary", x: -30, z: -25, ry: -0.35, pad: 6, lift: 0 },
    { id: "inn", x: 24.5, z: -33, ry: 0, pad: 8.5, lift: 0 },
    { id: "houseB", x: 40.5, z: -27.5, ry: -0.72, pad: 6.8, lift: 0 },
    { id: "houseC", x: 42, z: -11.5, ry: -1.5, pad: 6.5, lift: 0 },
    { id: "smithy", x: 34.5, z: 3.5, ry: -1.12, pad: 7, lift: 0 },
    { id: "cottageD", x: 15.8, z: 1.5, ry: 1.35, pad: 6, lift: 0 },
    { id: "cottageE", x: 23.8, z: 17.5, ry: 0.32, pad: 6, lift: 0 },
    { id: "houseF", x: 14.5, z: -45, ry: 0.2, pad: 6, lift: 0 },
    { id: "houseG", x: 50, z: -45, ry: -0.5, pad: 6.4, lift: 0 },
    { id: "houseH", x: 58, z: -22, ry: -1.9, pad: 6.4, lift: 0 },
    { id: "barn", x: 58, z: 9, ry: -1.2, pad: 9, lift: 0 },
    { id: "chapel", x: 36, z: -71, ry: -0.12, pad: 12, lift: 0 },
];

export function site(id: string): Site {
    for (const s of sites) if (s.id === id) return s;
    throw new Error("unknown site " + id);
}

export const SQUARE = { x: 24, z: -17.5, r: 9.5 };
/** The crank is on the side away from the road, so that the cart can pass. */
export const WELL = { x: 21.4, z: -19.2, ry: 0.35 + Math.PI };

export const paths: PathLine[] = [
    {
        name: "millroad", width: 3.0, wear: 1, points: [
            { x: -52, z: 92 }, { x: -41, z: 66 }, { x: -31, z: 44 }, { x: -28.5, z: 26 }, { x: -28, z: 12 },
            { x: -26.5, z: -3 }, { x: -22, z: -13 }, { x: -14, z: -20 }, { x: -8.7, z: -22 },
        ],
    },
    { name: "bridgeEast", width: 3.0, wear: 1, points: [{ x: 13.7, z: -22 }, { x: 18, z: -20.5 }, { x: 24, z: -17.5 }] },
    {
        name: "chapel", width: 2.3, wear: 0.95, points: [
            { x: 27, z: -20 }, { x: 32.5, z: -27 }, { x: 33.5, z: -39 }, { x: 38, z: -50 }, { x: 37.5, z: -60 }, { x: 35.2, z: -63.5 },
        ],
    },
    {
        name: "riverside", width: 2.5, wear: 1, points: [
            { x: 24, z: -14 }, { x: 26, z: -5 }, { x: 25.5, z: 5 }, { x: 28.5, z: 13 }, { x: 33, z: 24 }, { x: 45, z: 39 }, { x: 66, z: 52 }, { x: 110, z: 62 },
        ],
    },
    { name: "east", width: 2.8, wear: 1, points: [{ x: 27, z: -17.5 }, { x: 40, z: -19.5 }, { x: 53, z: -15 }, { x: 76, z: -13 }, { x: 118, z: -24 }, { x: 170, z: -30 }] },
    { name: "north", width: 1.8, wear: 0.85, points: [{ x: 18, z: -21 }, { x: 14.8, z: -28 }, { x: 13.2, z: -37 }, { x: 9, z: -52 }, { x: 4, z: -74 }, { x: -8, z: -108 }] },
    { name: "cottageD", width: 1.3, wear: 0.8, points: [{ x: 25.4, z: 0 }, { x: 20.5, z: 0.5 }] },
    { name: "cottageE", width: 1.2, wear: 0.8, points: [{ x: 29.2, z: 15.2 }, { x: 27.6, z: 15.6 }] },
    { name: "smithy", width: 2.4, wear: 1, points: [{ x: 26, z: -1 }, { x: 30.5, z: 1 }] },
    { name: "granary", width: 1.7, wear: 0.9, points: [{ x: -23.2, z: -10.8 }, { x: -26.6, z: -14.6 }, { x: -28.6, z: -20.2 }] },
    { name: "milldoor", width: 2.0, wear: 1, points: [{ x: -26.2, z: -2.2 }, { x: -20.6, z: -0.5 }] },
    { name: "millcottage", width: 1.4, wear: 0.8, points: [{ x: -26.5, z: -5 }, { x: -31, z: -6.5 }] },
    { name: "jetty", width: 1.2, wear: 0.7, points: [{ x: -29.5, z: 34 }, { x: -18, z: 33 }, { x: -7.6, z: 29.5 }] },
    { name: "barn", width: 2.0, wear: 0.9, points: [{ x: 41, z: 34 }, { x: 47, z: 22 }, { x: 53, z: 13 }] },
];

/** Crop fields, each a rotated rectangle. */
export type Field = { x: number; z: number; w: number; d: number; ry: number; kind: "wheat" | "plough" | "cabbage" | "stubble" };
export const fields: Field[] = [
    // The mowers have taken the first strip: what is left standing begins where they work.
    { x: 76.6, z: 29.05, w: 28.5, d: 24, ry: 0.35, kind: "wheat" },
    { x: 86, z: -42, w: 36, d: 26, ry: -0.2, kind: "wheat" },
    { x: 92, z: 4, w: 32, d: 20, ry: 0.05, kind: "plough" },
    { x: -52, z: -36, w: 20, d: 14, ry: 0.4, kind: "plough" },
    { x: 24.6, z: 25.2, w: 8, d: 5, ry: 0.32, kind: "cabbage" },
    { x: -43.5, z: -3.5, w: 8, d: 6, ry: 0.42, kind: "cabbage" },
    { x: 19.5, z: -52.5, w: 9, d: 5.5, ry: 0.2, kind: "cabbage" },
    { x: 60.6, z: 34.9, w: 5.6, d: 24, ry: 0.35, kind: "stubble" },
];

export const JETTY = { x: -7.0, z: 29.2, length: 5.2, width: 1.5, y: 0.62, ry: 0.36 };

/** A lord's castle on its crag, far up the valley. */
export const CASTLE = { x: -34, z: -372, y: 78, r: 62 };
/** Stones that stand clear of the river: x, z, radius. */
export const riverRocks: number[][] = [
    [-5.2, -1.2, 0.75], [-4.4, 0.6, 0.5], [2.6, -8.4, 0.85], [3.6, -7.2, 0.5], [0.2, -13.5, 0.6], [5.4, 16.5, 0.8], [4.2, 17.8, 0.45], [-6.6, 14.8, 0.65], [8.6, 34.4, 0.7],
    [2.2, 31.5, 0.55], [13.5, 48.5, 0.9], [15.2, 46.8, 0.5], [21.5, 57.5, 0.7], [5.6, -36, 0.8], [2.2, -39.5, 0.6], [-1.2, -58, 0.9],
];
/** Where two gardeners hoe between the rows: field, their place in its frame. They look along its x; the blade works 1.05 m ahead and 0.53 to the right. */
/** The woodcutter's block, clear of the track by which the cart comes through the third bay of the flume. */
export const CHOP = { x: -29.5, z: 2.6 };
export const hoers = [{ field: 4, x: -1.2, z: -0.11 }, { field: 5, x: 0.3, z: -0.61 }];

export const stalls: Site[] = [
    { id: "fruit", x: 29.6, z: -23.4, ry: -0.55, pad: 2.2, lift: 0 },
    { id: "cloth", x: 31.6, z: -16.6, ry: -1.45, pad: 2.2, lift: 0 },
    { id: "bread", x: 23.2, z: -9.6, ry: 2.95, pad: 2.2, lift: 0 },
    { id: "pots", x: 17.0, z: -24.2, ry: 0.75, pad: 2.2, lift: 0 },
];

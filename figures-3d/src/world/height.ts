// The land. One function gives the ground height everywhere, for the terrain mesh, the grass and everyone's feet.
import { clamp, fbm2, lerp, noise2, ridged2, smooth } from "./noise";
import { BRIDGE, CASTLE, fields, JETTY, MILL, paths, RACE, river, sites, SQUARE } from "./layout";

// Results of the latest lookup. Module variables avoid allocating a record per sample.
let nearD = 0, nearW = 0, nearSide = 1, nearIndex = 0;

// Nearest river segment for each 16 m cell, so a lookup only checks its neighbours.
const CELL = 16, SPAN = 400, CELLS = (SPAN * 2) / CELL;
const nearest: number[] = [];
for (let j = 0; j < CELLS; j++) {
    for (let i = 0; i < CELLS; i++) {
        const x = (i + 0.5) * CELL - SPAN, z = (j + 0.5) * CELL - SPAN;
        let best = 1e12, at = 0;
        for (let k = 0; k < river.length - 1; k++) {
            const d = (river[k].x - x) ** 2 + (river[k].z - z) ** 2;
            if (d < best) {
                best = d;
                at = k;
            }
        }
        nearest.push(at);
    }
}

/** Distance to the river's centre line; the half width there is left in riverHalf(). */
export function riverDistance(x: number, z: number): number {
    let best = 1e12, bi = 0, bt = 0;
    const n = river.length;
    let from = 0, to = n - 1;
    if (Math.abs(x) < SPAN && Math.abs(z) < SPAN) {
        const c = nearest[Math.floor((z + SPAN) / CELL) * CELLS + Math.floor((x + SPAN) / CELL)];
        from = Math.max(0, c - 9);
        to = Math.min(n - 1, c + 9);
    }
    for (let i = from; i < to; i++) {
        const a = river[i], b = river[i + 1];
        const dx = b.x - a.x, dz = b.z - a.z;
        const t = clamp(((x - a.x) * dx + (z - a.z) * dz) / (dx * dx + dz * dz), 0, 1);
        const ex = x - a.x - dx * t, ez = z - a.z - dz * t;
        const d2 = ex * ex + ez * ez;
        if (d2 < best) {
            best = d2;
            bi = i;
            bt = t;
        }
    }
    const a = river[bi], b = river[bi + 1];
    nearW = lerp(a.w, b.w, bt) * 0.5;
    nearIndex = bi + bt;
    nearSide = (b.x - a.x) * (z - a.z) - (b.z - a.z) * (x - a.x) > 0 ? -1 : 1;
    nearD = Math.sqrt(best);
    return nearD;
}

export function riverHalf(): number { return nearW; }
export function riverIndex(): number { return nearIndex; }
/** +1 on the village bank, -1 on the mill bank. */
export function riverSide(): number { return nearSide; }

/** Hills and valley before anything was built or dug. */
function landform(x: number, z: number, d: number): number {
    let h = 1.25 + 0.012 * Math.pow(Math.max(0, d - 10), 1.35);
    const kr = Math.hypot((x - 36) / 31, (z + 74) / 27);
    h += 6.6 * smooth(1.12, 0.3, kr);
    const wr = Math.hypot((x + 76) / 40, (z - 2) / 46);
    h += 5.2 * smooth(1, 0.12, wr);
    const gap = smooth(10, 95, d);
    const north = smooth(-92, -250, z);
    if (north > 0) h += north * gap * (30 + 26 * fbm2(x / 95 + 3.1, z / 95, 3));
    const r = Math.hypot(x, z * 1.05);
    const far = smooth(260, 1350, r);
    if (far > 0) {
        const south = smooth(-60, 260, z);
        const rough = ridged2(x / 560 + 11.3, z / 560 + 4.7, 5);
        const crag = smooth(520, 1100, r) * ridged2(x / 210 + 3.3, z / 210 + 7.9, 4);
        h += far * smooth(10, 160, d) * (10 + lerp(185, 85, south) * rough + 70 * crag * rough + 22 * fbm2(x / 150, z / 150, 3));
    }
    const mid = smooth(80, 190, r) * gap;
    if (mid > 0) h += mid * 9 * (0.5 + fbm2(x / 70 + 8.2, z / 70 + 1.4, 3));
    const cr = Math.hypot(x - CASTLE.x, z - CASTLE.z) * (1 + 0.16 * noise2(x / 24, z / 24));
    if (cr < CASTLE.r * 2.1) {
        // Steep crag with a level top.
        const k = smooth(CASTLE.r * 2.1, CASTLE.r * 0.55, cr);
        h = lerp(h, CASTLE.y, Math.pow(k, 1.35));
    }
    return h;
}

type Bounds = { x0: number; x1: number; z0: number; z1: number };
const pathBounds: Bounds[] = paths.map((p): Bounds => {
    const b: Bounds = { x0: 1e9, x1: -1e9, z0: 1e9, z1: -1e9 };
    const m = p.width + 2;
    for (const q of p.points) {
        b.x0 = Math.min(b.x0, q.x - m);
        b.x1 = Math.max(b.x1, q.x + m);
        b.z0 = Math.min(b.z0, q.z - m);
        b.z1 = Math.max(b.z1, q.z + m);
    }
    return b;
});

const padHeight: number[] = [];
for (const s of sites) padHeight.push(s.id === "mill" ? MILL.floor - 0.1 : landform(s.x, s.z, riverDistance(s.x, s.z)) + s.lift);

export function siteHeight(id: string): number {
    for (let i = 0; i < sites.length; i++) if (sites[i].id === id) return padHeight[i];
    throw new Error("unknown site " + id);
}

/** 0..1, how worn the ground is by feet and wheels. */
export function pathWear(x: number, z: number): number {
    let wear = 0;
    const wob = noise2(x * 0.9, z * 0.9) * 0.28 + noise2(x * 2.7, z * 2.7) * 0.12;
    for (let k = 0; k < paths.length; k++) {
        const p = paths[k], box = pathBounds[k];
        if (x < box.x0 || x > box.x1 || z < box.z0 || z > box.z1) continue;
        const half = p.width * 0.5;
        let best = 1e9;
        const pts = p.points;
        for (let i = 0; i < pts.length - 1; i++) {
            const a = pts[i], b = pts[i + 1];
            const dx = b.x - a.x, dz = b.z - a.z;
            const t = clamp(((x - a.x) * dx + (z - a.z) * dz) / (dx * dx + dz * dz), 0, 1);
            const d2 = (x - a.x - dx * t) ** 2 + (z - a.z - dz * t) ** 2;
            if (d2 < best) best = d2;
        }
        const d = Math.sqrt(best) + wob;
        if (d < half + 1) wear = Math.max(wear, p.wear * smooth(half + 0.75, half - 0.45, d));
    }
    const sq = Math.hypot((x - SQUARE.x) / 1.1, z - SQUARE.z) + wob * 2.2;
    wear = Math.max(wear, smooth(SQUARE.r + 0.6, SQUARE.r - 1.6, sq));
    // The mill yard is trodden bare as well.
    const yard = Math.hypot((x + 23) / 1.25, z + 1) + wob * 2;
    wear = Math.max(wear, 0.92 * smooth(6.6, 4.4, yard));
    return wear;
}

/** 0..1, how close to a building footprint. */
export function siteCover(x: number, z: number): number {
    let c = 0;
    for (const s of sites) {
        const d = Math.hypot(x - s.x, z - s.z);
        if (d < s.pad + 2) c = Math.max(c, smooth(s.pad + 1.2, s.pad - 2.6, d));
    }
    return c;
}

/** 0 outside a field; otherwise 1 wheat, 2 plough, 3 cabbage, 4 stubble, plus the edge blend in fieldBlend(). */
let blend = 0;
export function fieldKind(x: number, z: number): number {
    blend = 0;
    let kind = 0;
    for (const f of fields) {
        const c = Math.cos(f.ry), s = Math.sin(f.ry);
        const dx = x - f.x, dz = z - f.z;
        const u = Math.abs(dx * c - dz * s) - f.w * 0.5, v = Math.abs(dx * s + dz * c) - f.d * 0.5;
        const e = Math.max(u, v);
        if (e < 0) {
            blend = smooth(0, -0.7, e);
            kind = f.kind === "wheat" ? 1 : f.kind === "plough" ? 2 : f.kind === "stubble" ? 4 : 3;
        }
    }
    return kind;
}
export function fieldBlend(): number { return blend; }

export function groundHeight(x: number, z: number): number {
    const d = riverDistance(x, z);
    const half = nearW * (1 + 0.09 * noise2(x / 4.5 + 5, z / 4.5));
    let h = landform(x, z, d);
    let calm = 0;
    for (let i = 0; i < sites.length; i++) {
        const s = sites[i];
        const ds = Math.hypot(x - s.x, z - s.z);
        if (ds < s.pad + 7) {
            const k = smooth(s.pad + 6, s.pad - 0.6, ds);
            h = lerp(h, padHeight[i], k);
            calm = Math.max(calm, k);
        }
    }
    const sq = smooth(SQUARE.r + 7, SQUARE.r - 2, Math.hypot(x - SQUARE.x, z - SQUARE.z));
    if (sq > 0) {
        h = lerp(h, 1.78, sq);
        calm = Math.max(calm, sq);
    }
    for (let e = -1; e <= 1; e += 2) {
        const k = smooth(5.5, 1.6, Math.hypot(x - (BRIDGE.x + e * (BRIDGE.half + 1.2)), z - BRIDGE.z));
        h = lerp(h, BRIDGE.foot - 0.06, k);
        calm = Math.max(calm, k);
    }
    const near = Math.abs(x) < 190 && Math.abs(z) < 190;
    const wear = near ? pathWear(x, z) : 0;
    const quiet = (1 - calm * 0.85) * (1 - wear * 0.7);
    h += quiet * (0.34 * noise2(x / 13, z / 13) + 0.1 * noise2(x / 4.1 + 3, z / 4.1) + 0.03 * noise2(x / 1.4, z / 1.4 + 8));
    h -= wear * 0.09 * (1 - calm * 0.6);
    // River bed and banks.
    const bank = 4.2 + 2.6 * noise2(x / 17 + 9, z / 17);
    if (d < half + bank + 1) {
        if (d < half) {
            const t = d / half;
            h = -0.1 - 1.3 * Math.pow(1 - t * t, 0.72) - 0.12 * noise2(x / 1.8, z / 1.8) * (1 - t);
        } else {
            h = lerp(-0.1, h, Math.pow(smooth(-0.6, bank, d - half), 1.25));
        }
    }
    // The tail race leaves the wheel pit.
    if (x > RACE.x0 - 1 && x < RACE.x1 + 1.5) {
        const cz = Math.abs(z - RACE.z);
        const k = smooth(RACE.half + 0.52, RACE.half + 0.08, cz) * smooth(RACE.x0 - 0.7, RACE.x0 - 0.1, x);
        if (k > 0) h = Math.min(h, lerp(h, -0.62, k));
    }
    return h;
}

/** Height of whatever a walker would stand on: bridge deck, jetty or ground. */
export function walkHeight(x: number, z: number): number {
    const u = (x - BRIDGE.x) / BRIDGE.half;
    if (Math.abs(u) < 1 && Math.abs(z - BRIDGE.z) < BRIDGE.width * 0.5 + 0.2) return bridgeDeck(x);
    const c = Math.cos(JETTY.ry), s = Math.sin(JETTY.ry);
    const jx = (x - JETTY.x) * c - (z - JETTY.z) * s, jz = (x - JETTY.x) * s + (z - JETTY.z) * c;
    if (jx > -1 && jx < JETTY.length && Math.abs(jz) < JETTY.width * 0.5) return JETTY.y;
    return groundHeight(x, z);
}

export function bridgeDeck(x: number): number {
    const u = clamp((x - BRIDGE.x) / BRIDGE.half, -1, 1);
    return BRIDGE.foot + (BRIDGE.crown - BRIDGE.foot) * Math.pow(1 - u * u, 1.15);
}

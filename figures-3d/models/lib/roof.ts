// Roofs of straw and of riven oak. The ridge runs along X in the model's current frame.
import { Vector3 } from "three";
import { clamp, noise2, smooth } from "../../src/world/noise";
import { hex, Model, Tint, vary } from "./kit";
import { beam, board, CLEFT, dye, hewn, log, mixTint, plate, times } from "./build";

const P = new Vector3(), Q = new Vector3(), A = new Vector3(), B = new Vector3(), C = new Vector3(), N = new Vector3();
const rgb = (r: number, g: number, b: number): Tint => ({ r, g, b });

/** Straw that has seen one winter, ten, and thirty. */
export const freshStraw = hex(0xc4a467), straw = hex(0x9c8b69), oldStraw = hex(0x7f7361);

/** An eyebrow: near `x` on the front (side 1) or back (-1) the eave draws back and lifts over a door or window. */
export type Brow = { side: number; x: number; wide: number; back: number; up: number };

/** What closes a roof at one end: "gable" cuts it off square; "hip" slopes it from `top` at the ridge's end down to `foot` at the edge. */
export type End = { kind: "gable" | "hip"; edge: number; ridge: number; top: number; foot: number };

export type Shape = {
    /** Left and right ends; `edge` is where the straw stops, `ridge` where the ridge does. */
    left: End; right: End;
    /** Edges of the straw in front and behind, with the height of its outer skin there. */
    front: number; back: number; eaveFront: number; eaveBack: number;
    ridge: number; ridgeZ: number; thick: number; sag: number; seed: number;
    /** Corner radius at hipped ends, and how far the eaves kick up. */
    round: number; flare: number; brows: Brow[];
};

export function gableEnd(edge: number): End { return { kind: "gable", edge, ridge: edge, top: 0, foot: 0 }; }
export function hipEnd(edge: number, ridge: number, top: number, foot: number): End { return { kind: "hip", edge, ridge, top, foot }; }

function smin(a: number, b: number, k: number): number {
    const h = clamp(0.5 + (0.5 * (b - a)) / k, 0, 1);
    return b + (a - b) * h - k * h * (1 - h);
}

export class Skin {
    readonly f: Shape;
    constructor(f: Shape) { this.f = f; }
    ridgeAt(x: number): number {
        const f = this.f, mid = (f.left.ridge + f.right.ridge) / 2, half = Math.max(0.5, (f.right.ridge - f.left.ridge) / 2);
        return f.ridge - f.sag * Math.cos(clamp((x - mid) / half, -1, 1) * Math.PI * 0.5) + 0.03 * noise2(x * 0.8 + f.seed, 5.5);
    }
    /** Height of the long slopes alone, as if no hip cut them. */
    slope(x: number, z: number): number {
        const f = this.f, d = Math.abs(z - f.ridgeZ), fore = z >= f.ridgeZ, run = fore ? f.front - f.ridgeZ : f.ridgeZ - f.back, eave = fore ? f.eaveFront : f.eaveBack;
        // The slope is straight but for a rounded ridge and a kick at the eaves; the sag of the ridge dies out down the slope.
        const fall = (f.ridge - eave + f.flare) / run, k = d / run, top = f.ridge - (f.ridge - this.ridgeAt(x)) * (1 - 0.75 * Math.min(1, k));
        let y = top - fall * (Math.sqrt(d * d + 0.03) - 0.173) + f.flare * k * k * k;
        for (const b of f.brows) {
            if ((b.side > 0) !== fore) continue;
            const w = 1 - smooth(0.15, 1, Math.abs(x - b.x) / b.wide);
            if (w > 0) y += b.up * w * smooth(0.35, 0.95, k);
        }
        return y;
    }
    hip(e: End, x: number): number {
        const run = Math.abs(e.edge - e.ridge), d = Math.max(0, e.edge > e.ridge ? x - e.ridge : e.ridge - x), k = d / run, kick = this.f.flare * 0.8;
        return e.top - ((e.top - e.foot + kick) / run) * d + kick * k * k * k;
    }
    top(x: number, z: number): number {
        const f = this.f;
        let y = this.slope(x, z);
        if (f.right.kind === "hip" && x > f.right.ridge) y = smin(y, this.hip(f.right, x), 0.42);
        if (f.left.kind === "hip" && x < f.left.ridge) y = smin(y, this.hip(f.left, x), 0.42);
        return y;
    }
    /** Where the straw stops in front or behind, at x. */
    eave(x: number, side: number): number {
        const f = this.f, full = side > 0 ? f.front : f.back;
        let z = full;
        for (const e of [f.left, f.right]) {
            if (e.kind !== "hip" || f.round < 0.05 || e.foot > (side > 0 ? f.eaveFront : f.eaveBack) + 0.8) continue;
            const over = e === f.right ? x - (e.edge - f.round) : e.edge + f.round - x;
            if (over > 0) z = Math.sign(full) * (Math.abs(full) - f.round + Math.sqrt(Math.max(0, f.round * f.round - over * over)));
        }
        for (const b of f.brows) if (b.side === side) z -= side * b.back * (1 - smooth(0.1, 1, Math.abs(x - b.x) / b.wide));
        return z + 0.022 * noise2(x * 2.3 + f.seed, side * 4.1) + 0.03 * noise2(x * 0.7, side * 9.3 + f.seed);
    }
    /** Edge of a hipped end at z. */
    side(e: End, z: number): number {
        const f = this.f, out = e.edge > e.ridge ? 1 : -1, lim = z > f.ridgeZ ? f.front : f.back;
        let x = e.edge;
        if (f.round > 0.05 && e.foot <= (z > f.ridgeZ ? f.eaveFront : f.eaveBack) + 0.8) {
            const over = Math.abs(z) - (Math.abs(lim) - f.round);
            if (over > 0) x = e.edge - out * (f.round - Math.sqrt(Math.max(0, f.round * f.round - over * over)));
        }
        return x + 0.022 * noise2(z * 2.3 + f.seed, 6.1 + out);
    }
}

function solve(lo: number, hi: number, f: (v: number) => number): number {
    // f is positive at lo and negative at hi.
    let a = lo, b = hi;
    for (let i = 0; i < 18; i++) {
        const c = (a + b) / 2;
        if (f(c) > 0) a = c;
        else b = c;
    }
    return (a + b) / 2;
}

/** One stem of straw: a sliver with its broad side up. */
export function stem(m: Model, p: Vector3, along: Vector3, up: Vector3, len: number, wide: number, t: Tint): void {
    const b = m.batch("thatch"), r = m.rng, u = r.next() * 5, v = r.next() * 5;
    C.crossVectors(along, up).normalize().multiplyScalar(wide * 0.5);
    A.copy(p).addScaledVector(along, len);
    P.copy(p).sub(C);
    const k = b.add(P, up, u, v, t);
    P.copy(p).add(C);
    b.add(P, up, u + 0.02, v, t);
    P.copy(A).add(C).addScaledVector(up, -len * 0.06);
    b.add(P, up, u + 0.02, v - len, t);
    b.idx.push(k, k + 1, k + 2);
}

export type Straw = {
    tint: Tint; under?: number; ridge?: "riders" | "rods" | "sods"; reach?: number; loose?: number;
    /** Soot by the smoke holes, moss on the shaded side, and whether the straw is patched. */
    /** Length of a cell down the slope. */
    fine?: number; soot?: number; moss?: number; patched?: number; capOver?: number; poles?: Tint;
};

/** A whole straw roof over the given shape. */
export function thatched(m: Model, s: Skin, o: Straw): void {
    const f = s.f, r = m.rng, t = o.tint, under = o.under ?? 0.9, hipL = f.left.kind === "hip", hipR = f.right.kind === "hip";
    const smokeAt = [f.left.ridge, f.right.ridge];
    const tone = (x: number, z: number, down: number, edge: number): Tint => {
        const k = 0.92 + 0.17 * noise2(x * 0.55 + f.seed, z * 0.6 + down * 0.3) + 0.09 * noise2(x * 2.3, down * 2.1 + f.seed) - 0.16 * smooth(0.3, 0, edge);
        let c = times(t, k);
        // Repairs: whole strips laid later than the rest.
        const strip = noise2(Math.floor(x / 1.3 + 0.35 * noise2(down * 0.8, 2.2)) * 5.7 + f.seed, (z > f.ridgeZ ? 3 : 8) + Math.floor(down / 2.4) * 4.1);
        c = mixTint(c, times(mixTint(freshStraw, t, 0.35), k * 0.9), 0.5 * (o.patched ?? 0.7) * smooth(0.4, 0.62, strip + 0.12 * noise2(x * 2.6, down * 2.2)));
        const green = (o.moss ?? 0.5) * (z < f.ridgeZ ? 0.9 : 0.4) * smooth(0.05, 0.6, noise2(x * 0.45 + 7, down * 0.6 + f.seed) + 0.25 * noise2(x * 2.4, down * 2.8));
        c = mixTint(c, rgb(0.1, 0.105, 0.045), green * 0.34);
        for (const x0 of smokeAt) c = times(c, 1 - 0.55 * (o.soot ?? 0) * smooth(1.5, 0.1, Math.hypot(x - x0, down * 0.9)));
        return c;
    };
    /** Straw lies in courses; each one ends in a low, ragged step. */
    const lay = (x: number, z: number, along: number, down: number, fade: number): number => {
        const phase = down / 0.31 + 0.45 * noise2(along * 0.9 + f.seed, down * 0.4) + 0.12 * noise2(along * 5.1, 3.3), saw = phase - Math.floor(phase);
        const deep = 0.03 * clamp(0.55 + 0.75 * noise2(along * 0.55 + f.seed, down * 0.7), 0.08, 1.2);
        return fade * deep * Math.pow(saw, 1.4) + 0.05 * noise2(x * 0.75 + f.seed, z * 1.25) + 0.02 * noise2(x * 2.7, z * 3.3 + f.seed) + fade * 0.01 * noise2(along * 8.3 + f.seed, down * 3.1);
    };
    /** A slope as lines that run downhill from start to end, `u` metres along the roof each. */
    const sheet = (count: number, start: (i: number) => number[], end: (i: number) => number[], along: (i: number) => number, flip: boolean, cutEnds: boolean[], hipSide: number): void => {
        let longest = 0;
        for (let i = 0; i < count; i++) {
            const a = start(i), b = end(i);
            longest = Math.max(longest, Math.hypot(b[0] - a[0], b[1] - a[1], s.top(b[0], b[1]) - s.top(a[0], a[1])));
        }
        const rows = Math.max(4, Math.round(longest / (o.fine ?? 0.085))), pos: number[] = [], uv: number[] = [], col: Tint[] = [], u0 = r.next() * 9, v0 = r.next() * 9;
        const raw: number[][] = [];
        for (let j = 0; j <= rows; j++) raw.push([]);
        const crown = hipSide === 0 ? f.ridgeZ : hipSide > 0 ? f.right.ridge : f.left.ridge;
        for (let i = 0; i < count; i++) {
            const a = start(i), b = end(i), gone = Math.abs((hipSide === 0 ? a[1] : a[0]) - crown), high = hipSide === 0 ? s.ridgeAt(a[0]) : (hipSide > 0 ? f.right : f.left).top;
            let down = gone < 0.06 ? 0 : Math.hypot(gone, high - s.top(a[0], a[1])), py = 0;
            for (let j = 0; j <= rows; j++) {
                const k = j / rows, x = a[0] + (b[0] - a[0]) * k, z = a[1] + (b[1] - a[1]) * k, y = s.top(x, z), e = 0.04;
                if (j > 0) down += Math.hypot(y - py, Math.hypot(b[0] - a[0], b[1] - a[1]) / rows);
                py = y;
                N.set(s.top(x - e, z) - s.top(x + e, z), 2 * e, s.top(x, z - e) - s.top(x, z + e)).normalize();
                const fold = hipSide === 0 ? smooth(0, 0.5, Math.min(hipR ? Math.abs(s.slope(x, z) - s.hip(f.right, x)) + (x < f.right.ridge ? 9 : 0) : 9, hipL ? Math.abs(s.slope(x, z) - s.hip(f.left, x)) + (x > f.left.ridge ? 9 : 0) : 9)) : smooth(0, 0.5, Math.abs(s.slope(x, z) - s.hip(hipSide > 0 ? f.right : f.left, x)));
                const d = lay(x, z, along(i), down, fold), droop = cutEnds[0] && i < 2 || cutEnds[1] && i > count - 3 ? 0.03 : 0;
                raw[j].push(x + N.x * d, y + N.y * d - droop, z + N.z * d, down, along(i));
            }
        }
        // Rows from the eave up, so the front faces out.
        for (let j = rows; j >= 0; j--) for (let i = 0; i < count; i++) {
            const o0 = i * 5, x = raw[j][o0], y = raw[j][o0 + 1], z = raw[j][o0 + 2], down = raw[j][o0 + 3];
            pos.push(x, y, z);
            uv.push(raw[j][o0 + 4] + u0, v0 - down);
            col.push(tone(x, z, down, raw[rows][o0 + 3] - down));
        }
        plate(m, "thatch", rows + 1, count, pos, uv, col, flip);
        // The cut edge at the eaves and the underside behind it.
        const cutRow = (pts: number[][], outs: number[][], n: number): void => {
            // pts: skin points along the edge; outs: per point the way out (3) and the skin's normal (3).
            const steps = [[0, 0], [0.035, 0.22], [0.03, 0.6], [-0.03, 0.93], [-0.16, 1.0], [-under, 1.0]], q: number[] = [], w: number[] = [], c: Tint[] = [];
            for (let k = 0; k < steps.length; k++) for (let i = 0; i < n; i++) {
                const th = f.thick * (1 + 0.1 * noise2(i * 0.7 + f.seed, 3.7));
                const out = steps[k][0] + (k > 0 && k < 4 ? 0.018 * noise2(i * 1.9 + k * 7, f.seed) : 0);
                const x = pts[i][0] + outs[i][0] * out - outs[i][3] * steps[k][1] * th, z = pts[i][2] + outs[i][2] * out - outs[i][5] * steps[k][1] * th;
                let y = pts[i][1] + outs[i][1] * out - outs[i][4] * steps[k][1] * th;
                // Where another slope passes over, the underside stays below it.
                if (k > 3) y = Math.min(y, s.top(x, z) - th * 0.85);
                q.push(x, y, z);
                w.push(pts[i][3] + u0, v0 + (k < 4 ? steps[k][1] * th * 2.6 : 1 + k));
                c.push(times(t, k === 0 ? 0.86 : k < 4 ? 0.74 - 0.08 * k : 0.34));
            }
            plate(m, "thatch", steps.length, n, q, w, c, !flip, 0.02);
        };
        const pts: number[][] = [], outs: number[][] = [];
        const normalAt = (x: number, z: number): void => {
            const e = 0.04;
            N.set(s.top(x - e, z) - s.top(x + e, z), 2 * e, s.top(x, z - e) - s.top(x, z + e)).normalize();
        };
        for (let i = 0; i < count; i++) {
            const o0 = i * 5, a = raw[rows], e = end(i), l = end(Math.max(0, i - 1)), q = end(Math.min(count - 1, i + 1));
            // Cut square to the edge as it runs in plan, which carries it smoothly round corners and brows.
            let hx = -(q[1] - l[1]), hz = q[0] - l[0];
            const w = Math.hypot(hx, hz) * (flip ? -1 : 1);
            hx /= w;
            hz /= w;
            Q.set(hx, (s.top(e[0], e[1]) - s.top(e[0] - hx * 0.12, e[1] - hz * 0.12)) / 0.12, hz).normalize();
            normalAt(e[0], e[1]);
            pts.push([a[o0], a[o0 + 1], a[o0 + 2], along(i)]);
            outs.push([Q.x, Q.y, Q.z, N.x, N.y, N.z]);
        }
        cutRow(pts, outs, count);
        // Square-cut ends show the side of the coat.
        for (let e = 0; e < 2; e++) {
            if (!cutEnds[e]) continue;
            const i = e === 0 ? 0 : count - 1, dir = e === 0 ? -1 : 1, steps = [[0, 0], [0.03, 0.2], [0.03, 0.62], [-0.03, 0.95], [-0.5, 1.0]], q: number[] = [], w: number[] = [], c: Tint[] = [];
            for (let k = 0; k < steps.length; k++) for (let j = 0; j <= rows; j++) {
                const o0 = i * 5, x = raw[j][o0], y = raw[j][o0 + 1], z = raw[j][o0 + 2], v = steps[k][1] * f.thick;
                normalAt(clamp(x, f.left.edge + 0.1, f.right.edge - 0.1), z);
                q.push(x + dir * (steps[k][0] + (k > 0 && k < 4 ? 0.015 * noise2(j * 1.3 + k * 5, f.seed + e) : 0)), y - N.y * v, z - N.z * v);
                w.push(v + u0 + dir * steps[k][0] * 0.5, v0 - raw[j][o0 + 3]);
                c.push(times(t, k === 0 ? 0.84 : k < 4 ? 0.7 - 0.07 * k : 0.34));
            }
            plate(m, "thatch", steps.length, rows + 1, q, w, c, (e === 0) !== flip, 0.02);
        }
        // Loose ends: a fringe at the cut, and tufts the wind has pulled.
        const fringe = Math.round(count * 0.16 * 150 * (o.loose ?? 1));
        for (let k = 0; k < fringe; k++) {
            const i = Math.min(count - 2, r.int(count - 1)), g = r.next(), p = pts[i], q = pts[i + 1], n = outs[i], v = r.next() * f.thick * 0.95;
            m.point(p[0] + (q[0] - p[0]) * g - n[3] * v, p[1] + (q[1] - p[1]) * g - n[4] * v, p[2] + (q[2] - p[2]) * g - n[5] * v, Q);
            const far = r.next() * r.next();
            m.dir(n[0] + r.spread(0.22), n[1] - 0.1 - r.next() * 0.35, n[2] + r.spread(0.22), B).normalize();
            m.dir(n[3], n[4] + 0.2, n[5], N).normalize();
            stem(m, Q, B, N, 0.03 + 0.12 * far, r.range(0.004, 0.008), vary(times(t, 0.95 - v * 0.8), r, 0.3));
        }
        const tufts = Math.round(count * 0.16 * longest * 4.5 * (o.loose ?? 1));
        for (let k = 0; k < tufts; k++) {
            const i = r.int(count - 1), j = r.int(rows - 1), o0 = i * 5, x = raw[j][o0], y = raw[j][o0 + 1], z = raw[j][o0 + 2], x1 = raw[j + 1][o0], y1 = raw[j + 1][o0 + 1], z1 = raw[j + 1][o0 + 2];
            const many = r.chance(0.12) ? 9 : 3, g = r.next(), h = r.next(), xn = raw[j][o0 + 5] - x, yn = raw[j][o0 + 6] - y, zn = raw[j][o0 + 7] - z;
            normalAt(x, z);
            const nx = N.x, ny = N.y, nz = N.z, wild = many > 4 ? 0.55 : 0.22, c = tone(x, z, raw[j][o0 + 3], 1);
            for (let q = 0; q < many; q++) {
                m.point(x + xn * g + r.spread(0.03), y + yn * g + (y1 - y) * h, z + zn * g + (z1 - z) * h + r.spread(0.03), Q);
                m.dir(x1 - x + r.spread(wild) * 0.1, y1 - y, z1 - z + r.spread(wild) * 0.1, B).normalize();
                m.dir(nx, ny, nz, N).normalize();
                B.addScaledVector(N, r.range(0.02, many > 4 ? 0.5 : 0.2)).normalize();
                stem(m, Q, B, N, r.range(0.09, 0.26), r.range(0.006, 0.012), vary(mixTint(c, freshStraw, r.next() * 0.35), r, 0.25));
            }
        }
    };
    // Long slopes.
    for (const side of [1, -1]) {
        const reach = (e: End, out: number): number => {
            if (e.kind === "gable") return e.edge;
            const far = e.edge - out * 0.02, bare = (x: number): number => s.hip(e, x) - s.slope(x, s.eave(x, side));
            return bare(far) > 0 ? far : solve(e.ridge, far, bare);
        };
        const x0 = reach(f.left, -1), x1 = reach(f.right, 1), n = Math.max(6, Math.round((x1 - x0) / 0.16));
        const at = (i: number): number => x0 + ((x1 - x0) * i) / n;
        const begin = (x: number): number => {
            const e = hipR && x > f.right.ridge ? f.right : hipL && x < f.left.ridge ? f.left : undefined;
            if (e === undefined) return f.ridgeZ;
            const h = s.hip(e, x);
            return solve(f.ridgeZ, s.eave(x, side), (z) => s.slope(x, z) - h) - side * 0.05;
        };
        sheet(n + 1, (i) => [at(i), begin(at(i))], (i) => [at(i), s.eave(at(i), side)], at, side < 0, [f.left.kind === "gable" || Math.abs(x0 - f.left.edge) < 0.05, f.right.kind === "gable" || Math.abs(x1 - f.right.edge) < 0.05], 0);
    }
    // Hipped ends.
    for (const out of [1, -1]) {
        const e = out > 0 ? f.right : f.left;
        if (e.kind !== "hip") continue;
        const limit = (side: number): number => {
            const far = (side > 0 ? f.front : f.back) * 0.995, bare = (z: number): number => s.slope(s.side(e, z), z) - s.hip(e, s.side(e, z));
            return bare(far) > 0 ? far : solve(f.ridgeZ, far, bare);
        };
        const z0 = limit(-1), z1 = limit(1), n = Math.max(5, Math.round((z1 - z0) / 0.16)), at = (i: number): number => z0 + ((z1 - z0) * i) / n;
        const begin = (z: number): number => {
            const top = s.slope(e.ridge, z);
            if (top > e.top) return e.ridge;
            return solve(e.ridge, s.side(e, z), (x) => s.hip(e, x) - s.slope(x, z)) - out * 0.05;
        };
        sheet(n + 1, (i) => [begin(at(i)), at(i)], (i) => [s.side(e, at(i)), at(i)], at, out > 0, [false, false], out);
        // The smoke hole: under the ridge the end stands open and black.
        if (s.ridgeAt(e.ridge) - e.top > 0.25) {
            const q: number[] = [], w: number[] = [], c: Tint[] = [], half = solve(0, 2.5, (d) => s.slope(e.ridge, f.ridgeZ + d) - e.top);
            for (const k of [0, 1]) for (let i = 0; i <= 4; i++) {
                const z = f.ridgeZ - half + (half * 2 * i) / 4;
                q.push(e.ridge - out * 0.12, k === 0 ? e.top - 0.25 : s.slope(e.ridge, z) + 0.05, z);
                w.push(z, k);
                c.push(rgb(0.012, 0.01, 0.009));
            }
            plate(m, "thatch", 2, 5, q, w, c, out > 0);
            const wood = times(o.poles ?? hex(0x6d5f4e), 0.45);
            for (const d of [-0.5, 0.05, 0.55]) log(m, [e.ridge + out * 0.02, e.top - 0.1, f.ridgeZ + d * half, e.ridge + out * 0.02, s.slope(e.ridge, f.ridgeZ + d * half) + 0.02, f.ridgeZ + d * half], 0.045, wood, { sides: 5 });
        }
    }
    ridge(m, s, o, tone);
}

/** Straw folded over the ridge, and what holds it down. */
function ridge(m: Model, s: Skin, o: Straw, tone: (x: number, z: number, down: number, edge: number) => Tint): void {
    const f = s.f, r = m.rng, kind = o.ridge ?? "riders", over = o.capOver ?? 0.28, reach = o.reach ?? 0.72, x0 = f.left.ridge - (f.left.kind === "hip" ? over : -0.02), x1 = f.right.ridge + (f.right.kind === "hip" ? over : -0.02);
    const pole = o.poles ?? hex(0x857767), n = Math.round((x1 - x0) / 0.16), rows = 14, u0 = r.next() * 9;
    const place = (x: number, q: number, lift: number, out: Vector3): Vector3 => {
        // q runs from the front edge (-1) over the top (0) to the back edge (1).
        const side = q < 0 ? 1 : -1, d = Math.abs(q) * reach * (1 + 0.07 * noise2(x * 1.7 + f.seed, side * 3) + 0.05 * noise2(x * 6.1, side * 5 + f.seed)), fall = 0.7;
        const xx = clamp(x, f.left.edge, f.right.edge), y = s.slope(clamp(xx, f.left.ridge, f.right.ridge), f.ridgeZ + side * d * fall), e = 0.03, y2 = s.slope(clamp(xx, f.left.ridge, f.right.ridge), f.ridgeZ + side * (d * fall + e));
        N.set(0, e, side * (y - y2)).normalize();
        const puff = lift + 0.035 * noise2(x * 1.3 + f.seed, q * 2) + 0.012 * noise2(x * 5.3, q * 6 + f.seed);
        return out.set(x, y + N.y * puff, f.ridgeZ + side * d * fall + N.z * puff);
    };
    const pos: number[] = [], uv: number[] = [], col: Tint[] = [], cap = mixTint(o.tint, freshStraw, kind === "rods" ? 0.35 : 0.12);
    for (let j = 0; j <= rows; j++) for (let i = 0; i <= n; i++) {
        const q = (j / rows) * 2 - 1, x = x0 + ((x1 - x0) * i) / n;
        place(x, q, 0.11, P);
        const droop = f.left.kind === "hip" || f.right.kind === "hip" ? 0.05 * smooth(0.3, 0, Math.min(x - x0, x1 - x)) : 0;
        pos.push(P.x, P.y - droop, P.z);
        uv.push(x + u0, q < 0 ? q * reach : -q * reach + 0.7);
        const c = dye(tone(x, P.z, Math.abs(q) * reach, 1), rgb(cap.r / o.tint.r, cap.g / o.tint.g, cap.b / o.tint.b));
        col.push(kind === "sods" ? mixTint(c, rgb(0.1, 0.13, 0.045), 0.75 + 0.25 * noise2(x * 2.2, q * 3)) : times(c, 1 - 0.18 * smooth(0.8, 1, Math.abs(q))));
    }
    plate(m, "thatch", rows + 1, n + 1, pos, uv, col, false);
    // Its cut lower edges and ends.
    const strip = (k: number, count: number, at: (i: number) => number, out: number[], flip: boolean): void => {
        const q: number[] = [], w: number[] = [], c: Tint[] = [], b = pos;
        for (const step of [[0, 0], [0.02, 0.07], [-0.02, 0.17]]) for (let i = 0; i < count; i++) {
            const o0 = at(i) * 3;
            q.push(b[o0] + out[0] * step[0], b[o0 + 1] - step[1], b[o0 + 2] + out[1] * step[0]);
            w.push(i * 0.16, step[1] * 3 + k);
            c.push(times(cap, step[1] === 0 ? 0.8 : 0.5));
        }
        plate(m, "thatch", 3, count, q, w, c, flip, 0.015);
    };
    const across = n + 1;
    strip(1, across, (i) => i, [0, 1], true);
    strip(2, across, (i) => rows * across + i, [0, -1], false);
    strip(3, rows + 1, (j) => j * across, [-1, 0], false);
    strip(4, rows + 1, (j) => j * across + n, [1, 0], true);
    for (let k = 0; k < Math.round((x1 - x0) * 70 * (o.loose ?? 1)); k++) {
        const x = r.range(x0 + 0.05, x1 - 0.05), side = r.chance(0.5) ? 1 : -1;
        place(x, side * r.range(0.93, 1), 0.06, Q);
        place(x, side * 0.8, 0.06, A);
        B.subVectors(Q, A).normalize();
        B.x += r.spread(0.25);
        m.dir(B.x, B.y - 0.1, B.z, C).normalize();
        m.point(Q.x, Q.y, Q.z, P);
        Q.copy(P);
        B.copy(C);
        N.set(0, 1, 0);
        stem(m, Q, B, N, r.range(0.05, 0.16), r.range(0.006, 0.012), vary(cap, r, 0.3));
    }
    if (kind === "riders") {
        // Pairs of split poles ride the ridge and pin the straw with their weight.
        const count = Math.max(3, Math.round((x1 - x0) / 0.72));
        for (let i = 0; i < count; i++) {
            const x = x0 + 0.14 + ((x1 - x0 - 0.28) * (i + 0.5)) / count + r.spread(0.06), d = r.range(0.075, 0.105);
            for (const side of [1, -1]) {
                const e = x + side * d * 0.52, long = r.range(0.92, 1.12);
                place(e, -side * long, 0.16, A);
                place(e, -side * 0.12, 0.17, B);
                const ex = B.x - A.x, ey = B.y - A.y, ez = B.z - A.z, l = Math.hypot(ex, ey, ez), past = r.range(0.24, 0.4) + 0.12 * reach;
                const lean = r.spread(0.05);
                hewn(m, [A.x + lean, A.y, A.z, B.x, B.y, B.z, B.x + (ex / l) * past - lean, B.y + (ey / l) * past, B.z + (ez / l) * past], d, d * 0.62, vary(pole, r, 0.2), 0, 0.6, side * 0.8, { wane: 0.016, step: 0.7, set: [0, 2, 3, 10, 12] });
            }
        }
    } else if (kind === "rods") {
        // Hazel rods, twisted down with spars in a lattice.
        for (const side of [1, -1]) {
            for (const v of [0.34, 0.62, 0.88]) {
                const p: number[] = [];
                for (let i = 0; i <= 16; i++) {
                    place(x0 + 0.04 + ((x1 - x0 - 0.08) * i) / 16, side * v, 0.125, P);
                    p.push(P.x, P.y, P.z);
                }
                log(m, p, 0.022, pole, { sides: 5 });
            }
            const k = Math.round((x1 - x0) / 0.3);
            for (let i = 0; i < k; i++) for (const e of [0, 1]) {
                const xa = x0 + 0.06 + ((x1 - x0 - 0.12) * i) / k, xb = x0 + 0.06 + ((x1 - x0 - 0.12) * (i + 1)) / k;
                place(xa, side * (e === 0 ? 0.36 : 0.6), 0.13, P);
                place(xb, side * (e === 0 ? 0.6 : 0.36), 0.13, Q);
                log(m, [P.x, P.y, P.z, Q.x, Q.y, Q.z], 0.017, pole, { sides: 4 });
            }
        }
    }
}

/** Poles that carry the straw, showing under the eaves of one long side from the wall out. */
export function rafterTails(m: Model, s: Skin, side: number, x0: number, x1: number, wallZ: number, t: Tint): void {
    const n = Math.round((x1 - x0) / 0.62), f = s.f;
    for (let i = 0; i <= n; i++) {
        const x = x0 + ((x1 - x0) * i) / n + m.rng.spread(0.05), z1 = s.eave(x, side) - side * 0.14, z0 = wallZ - side * 0.35;
        log(m, [x, s.top(x, z0) - f.thick - 0.1, z0, x, s.top(x, z1) - f.thick - 0.075, z1], 0.085, t, { sides: 6, ends: "b" });
    }
}

// ---- Riven oak ---------------------------------------------------------------------------------------------------------

/** A boarded and shingled roof with straight gables. Heights are those of the shingles' upper face; the slope may break at a second pitch behind. */
export type Pitched = { x0: number; x1: number; front: number; back: number; eaveFront: number; eaveBack: number; ridge: number; ridgeZ: number; sag: number; seed: number };
export function pitchedTop(f: Pitched, x: number, z: number): number {
    const fore = z >= f.ridgeZ, run = fore ? f.front - f.ridgeZ : f.ridgeZ - f.back, k = Math.min(1.2, Math.abs(z - f.ridgeZ) / run), mid = (f.x0 + f.x1) / 2, half = (f.x1 - f.x0) / 2;
    const dip = f.sag * Math.cos(clamp((x - mid) / half, -1, 1) * Math.PI * 0.5) * (1 - k * 0.75) + 0.035 * noise2(x * 0.7 + f.seed, z * 0.6) + 0.012 * noise2(x * 2.1, z * 1.9 + f.seed);
    return f.ridge + ((fore ? f.eaveFront : f.eaveBack) - f.ridge) * k - dip;
}

const across = new Vector3(), corner = [new Vector3(), new Vector3(), new Vector3(), new Vector3()];
/**
 * One shingle: `o` is the middle of its tail on the roof's face, `up` runs up the slope and `n` out of it. `lift` holds the tail off the face.
 * With `slate` it is a slab of split stone instead of oak.
 */
export function shake(m: Model, o: Vector3, up: Vector3, n: Vector3, w: number, l: number, thick: number, lift: number, curl: number, t: Tint, slate = false): void {
    const r = m.rng, b = m.batch(slate ? "rubble" : "oak"), c = corner;
    across.crossVectors(up, n).normalize();
    c[0].copy(o).addScaledVector(across, -w * 0.485).addScaledVector(up, r.spread(0.014)).addScaledVector(n, lift + (r.chance(0.5) ? curl : 0));
    c[1].copy(o).addScaledVector(across, w * 0.485).addScaledVector(up, r.spread(0.014)).addScaledVector(n, lift + (r.chance(0.5) ? curl : 0));
    c[2].copy(o).addScaledVector(across, w * 0.485).addScaledVector(up, l).addScaledVector(n, 0.004);
    c[3].copy(o).addScaledVector(across, -w * 0.485).addScaledVector(up, l).addScaledVector(n, 0.004);
    const strip = CLEFT[r.int(CLEFT.length)], share = Math.min(1, w / 0.19), from = r.next() * (1 - share), v = slate ? r.next() * 4 : 50 + r.next();
    const u0 = slate ? 64 + r.next() * 4 : (strip + 0.05 + 0.9 * from) / 16, u1 = slate ? u0 + w : (strip + 0.05 + 0.9 * (from + share)) / 16;
    m.dir(n.x, n.y, n.z, N);
    const k = b.pos.length / 3;
    for (let q = 0; q < 4; q++) {
        m.point(c[q].x, c[q].y, c[q].z, P);
        b.add(P, N, q === 0 || q === 3 ? u0 : u1, v + (q < 2 ? 0 : slate ? l : l / 3), q < 2 ? times(t, 0.94) : t, 0.012);
    }
    b.idx.push(k, k + 1, k + 2, k, k + 2, k + 3);
    // Tail and sides, thick enough to throw a line of shadow.
    const edge = (a: number, e: number, dx: number, dy: number, dz: number, shade: number): void => {
        m.dir(dx, dy, dz, N).normalize();
        const g = b.pos.length / 3;
        for (const q of [a, e]) {
            m.point(c[q].x, c[q].y, c[q].z, P);
            b.add(P, N, q === a ? u0 : u1, v, times(t, shade), 0.008);
        }
        for (const q of [e, a]) {
            m.point(c[q].x - n.x * thick, c[q].y - n.y * thick, c[q].z - n.z * thick, P);
            b.add(P, N, q === a ? u0 : u1, v + 0.008, times(t, shade * 0.7), 0.008);
        }
        b.idx.push(g, g + 3, g + 2, g, g + 2, g + 1);
    };
    edge(0, 1, -up.x + n.x * 0.3, -up.y + n.y * 0.3, -up.z + n.z * 0.3, 0.72);
    edge(1, 2, across.x, across.y, across.z, 0.75);
    edge(3, 0, -across.x, -across.y, -across.z, 0.75);
}
/** Colour of one oak shingle: old ones silver, a few new ones brown, dark and mossy where rain lingers near the eave (`low` 1). */
export function shakeTint(m: Model, t: Tint, low: number, moss: number): Tint {
    const r = m.rng;
    let tone = mixTint(vary(t, r, 0.24), hex(0x8b8378), 0.28 + 0.4 * r.next());
    if (r.chance(0.06)) tone = vary(hex(0x9a7a55), r, 0.1);
    tone = mixTint(tone, hex(0x4c4036), low * 0.28 + (r.chance(0.14) ? 0.35 : 0));
    return mixTint(tone, rgb(0.1, 0.115, 0.045), moss * low * r.next());
}

export type Shingles = {
    wide?: number; show?: number; thick?: number; over?: number; barge?: Tint; moss?: number; cap?: boolean; soot?: (x: number, z: number) => number; stones?: boolean; tails?: boolean;
    /** Leaves out what another roof covers. */
    clip?: (x: number, z: number) => boolean; slate?: boolean;
};
/** Riven shingles or split stone, each piece cut, warped and weathered on its own. `cap` false leaves the ridge open. */
export function shingleRoof(m: Model, f: Pitched, t: Tint, o: Shingles = {}): void {
    const r = m.rng, wide = o.wide ?? 0.15, show = o.show ?? 0.2, thick = o.thick ?? 0.02, slate = o.slate ?? false, dark = hex(0x4c4036), barge = o.barge ?? hex(0x75675a);
    const up = new Vector3(), n = new Vector3(), a = new Vector3(), o3 = new Vector3();
    for (const side of [1, -1]) {
        const run = side > 0 ? f.front - f.ridgeZ : f.ridgeZ - f.back, rise = f.ridge - (side > 0 ? f.eaveFront : f.eaveBack), slope = Math.hypot(run, rise), rows = Math.ceil((slope + 0.02) / show);
        for (let j = 0; j < rows; j++) {
            const len = show * 2.15, wander = r.spread(0.01);
            let x = f.x0 - r.next() * wide * 0.5;
            while (x < f.x1) {
                // The last piece in a course is cut to the verge.
                const next = x + wide * r.range(0.6, 1.45), left = Math.max(x, f.x0 - 0.035), w = Math.min(next, f.x1 + 0.035) - left, cx = left + w / 2;
                x = next;
                if (w < 0.045) continue;
                // Distance up from the eave of this shingle's tail and head.
                const tail = j * show + wander + r.spread(0.016) + 0.02 * noise2(cx * 0.8 + f.seed, j * 0.3), head = Math.min(slope, tail + len), zt = f.ridgeZ + side * run * (1 - tail / slope), zh = f.ridgeZ + side * run * (1 - head / slope);
                if (o.clip !== undefined && o.clip(cx, zt)) continue;
                const yt = pitchedTop(f, cx, zt), yh = pitchedTop(f, cx, zh);
                up.set(r.spread(0.03), yh - yt, zh - zt);
                const l = up.length();
                if (l < 0.03 || r.chance(0.004)) continue;
                up.multiplyScalar(1 / l);
                n.set(0, Math.abs(zh - zt), side * (yh - yt)).normalize();
                a.crossVectors(up, n).normalize();
                n.crossVectors(a, up).normalize();
                const low = smooth(1.4, 0, tail), soot = o.soot === undefined ? 0 : o.soot(cx, zt);
                const tone = times(slate ? mixTint(vary(t, r, 0.28), rgb(0.1, 0.115, 0.045), (o.moss ?? 0.3) * (0.3 + 0.7 * low) * r.next()) : shakeTint(m, t, low, o.moss ?? 0.3), 1 - soot * 0.7);
                shake(m, o3.set(cx, yt, zt), up, n, w, l, thick, 0.036 + thick * 0.6, slate ? r.next() * 0.006 : r.chance(0.12) ? r.range(0.012, 0.03) : r.next() * 0.008, tone, slate);
            }
        }
        // Boards underneath, seen from below at the eaves and in open sheds.
        const cuts = Math.ceil((f.x1 - f.x0) / 1.4), pos: number[] = [], uv: number[] = [], col: Tint[] = [];
        for (let j = 0; j <= 5; j++) for (let i = 0; i <= cuts; i++) {
            const x = f.x0 + 0.02 + ((f.x1 - f.x0 - 0.04) * i) / cuts, z = f.ridgeZ + side * run * (1 - j / 5) * 0.996;
            pos.push(x, pitchedTop(f, x, z) - 0.05, z);
            uv.push((10 + 0.06 + 0.88 * ((j * 0.37) % 1)) / 16, x / 3);
            col.push(times(dark, 0.8));
        }
        plate(m, "oak", 6, cuts + 1, pos, uv, col, side > 0);
        if (o.tails !== false) {
            const count = Math.round((f.x1 - f.x0) / 0.62);
            for (let i = 0; i <= count; i++) {
                const x = f.x0 + 0.14 + ((f.x1 - f.x0 - 0.28) * i) / count, z0 = f.ridgeZ + side * (run - 0.04), z1 = f.ridgeZ + side * Math.max(0.3, run - (o.over ?? 0.5) - 0.35);
                beam(m, x, pitchedTop(f, x, z0) - 0.1, z0, x, pitchedTop(f, x, z1) - 0.1, z1, 0.1, 0.12, barge, side, 0, 0, { ends: "a", back: true, step: 2 });
            }
        }
        for (const x of [f.x0 + 0.03, f.x1 - 0.03]) {
            const p: number[] = [];
            for (let j = 0; j <= 4; j++) {
                const z = f.ridgeZ + side * run * (1 - j / 4) * 1.004;
                p.push(x, pitchedTop(f, x, z) - 0.1, z);
            }
            hewn(m, p, 0.21, 0.045, barge, x > (f.x0 + f.x1) / 2 ? 1 : -1, 0, 0, { set: [0, 2, 6, 8, 9], wane: 0.006, step: 9 });
        }
    }
    if (o.cap !== false) {
        // Two boards lapped over the ridge.
        const parts = Math.max(1, Math.round((f.x1 - f.x0) / 1.9));
        for (let i = 0; i < parts; i++) for (const side of [1, -1]) {
            const xa = f.x0 + ((f.x1 - f.x0) * i) / parts, xb = Math.min(f.x1, f.x0 + ((f.x1 - f.x0) * (i + 1)) / parts + 0.07), run = side > 0 ? f.front - f.ridgeZ : f.ridgeZ - f.back, fall = (f.ridge - (side > 0 ? f.eaveFront : f.eaveBack)) / run;
            board(m, xa, pitchedTop(f, xa, f.ridgeZ) + 0.05 - 0.09 * fall * 0.7, f.ridgeZ + side * 0.085, xb, pitchedTop(f, xb, f.ridgeZ) + 0.05 - 0.09 * fall * 0.7, f.ridgeZ + side * 0.085, 0.24, 0.026, vary(barge, r, 0.15), 0, side * fall, 1);
        }
    }
    if (o.stones === true) {
        // Poles laid along the slopes, weighted with field stones, instead of nails.
        for (const side of [1, -1]) {
            const run = side > 0 ? f.front - f.ridgeZ : f.ridgeZ - f.back;
            for (const k of [0.16, 0.5, 0.86]) {
                const z = f.ridgeZ + side * run * k, p: number[] = [];
                for (let i = 0; i <= 6; i++) {
                    const x = f.x0 - 0.1 + ((f.x1 - f.x0 + 0.2) * i) / 6;
                    p.push(x, pitchedTop(f, x, z) + 0.095, z + side * 0.02 * noise2(x, k * 9));
                }
                log(m, p, 0.1, barge, { sides: 7, ends: "ab" });
                let x = f.x0 + 0.3;
                while (x < f.x1 - 0.2) {
                    const w = r.range(0.22, 0.36), h = r.range(0.13, 0.2);
                    cobble(m, x, pitchedTop(f, x, z - side * 0.17) + h * 0.38 + 0.03, z - side * 0.17, w, h, r.range(0.2, 0.3), hex(0x9a9486));
                    x += r.range(0.75, 1.25);
                }
            }
        }
    }
}

/** Rounded field stone. */
export function cobble(m: Model, x: number, y: number, z: number, w: number, h: number, d: number, t: Tint): void {
    const r = m.rng, b = m.batch("rubble"), nu = 9, nv = 6, seed = r.next() * 50, turn = r.next() * 3, cs = Math.cos(turn), sn = Math.sin(turn), base = b.pos.length / 3, tone = vary(t, r, 0.16), u0 = 64 + r.next() * 4, v0 = r.next() * 4;
    for (let j = 0; j <= nv; j++) for (let i = 0; i <= nu; i++) {
        const a = (i / nu) * Math.PI * 2, e = (j / nv - 0.5) * Math.PI, ca = Math.cos(a) * Math.cos(e), sa = Math.sin(a) * Math.cos(e), up = Math.sin(e);
        const k = 0.5 * (1 + 0.16 * noise2(ca * 1.7 + seed, sa * 1.7 + up) + 0.08 * noise2(ca * 4 + seed, up * 4 + sa * 3)), px = ca * k * w, pz = sa * k * d;
        m.point(x + px * cs + pz * sn, y + up * k * h, z - px * sn + pz * cs, P);
        N.set(ca / w, up / h, sa / d).normalize();
        m.dir(N.x * cs + N.z * sn, N.y, -N.x * sn + N.z * cs, Q);
        b.add(P, Q, u0 + (i / nu) * w * 2.4, v0 + (j / nv) * h * 1.6, tone, 0.01);
    }
    for (let j = 0; j < nv; j++) for (let i = 0; i < nu; i++) {
        const k = base + j * (nu + 1) + i;
        b.idx.push(k, k + nu + 1, k + 1, k + 1, k + nu + 1, k + nu + 2);
    }
}

/** A stork's nest: a deep ring of sticks on whatever stands at (x, y, z), lined with straw. */
export function nest(m: Model, x: number, y: number, z: number, d: number, h: number): void {
    const r = m.rng, bark = hex(0x6b5b49), pos: number[] = [], uv: number[] = [], col: Tint[] = [], n = 14;
    for (const q of [[0.36, 0], [0.5, h * 0.55], [0.48, h * 0.95], [0.3, h * 0.8], [0.02, h * 0.66]]) for (let i = 0; i <= n; i++) {
        const a = (i / n) * Math.PI * 2, k = q[0] * d * (1 + 0.1 * noise2(i * 1.7, q[1] * 5));
        pos.push(x + Math.sin(a) * k, y + q[1], z + Math.cos(a) * k);
        uv.push(a * 0.4, q[1] * 2 + q[0]);
        col.push(times(oldStraw, q[0] < 0.4 && q[1] > 0 ? 0.55 : 0.4));
    }
    plate(m, "thatch", 5, n + 1, pos, uv, col, false, 0.03);
    for (let i = 0; i < 150; i++) {
        const a = r.next() * 6.283, v = r.next(), k = d * (0.4 + 0.12 * Math.sin(v * 2.6)), long = r.range(0.25, 0.7), t = a + Math.PI / 2 + r.spread(0.6);
        const cx = x + Math.sin(a) * k, cz = z + Math.cos(a) * k, cy = y + v * h, dx = Math.sin(t) * long * 0.5, dz = Math.cos(t) * long * 0.5, dy = r.spread(0.09);
        log(m, [cx - dx, cy - dy, cz - dz, cx + dx, cy + dy, cz + dz], r.range(0.009, 0.02), times(bark, r.range(0.7, 1.5)), { sides: 3, knobby: 0.3 });
    }
}

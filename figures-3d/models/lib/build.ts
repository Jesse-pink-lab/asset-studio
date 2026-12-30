// What the buildings are made of: tight rubble, cut stone, hewn timber and daub. Every piece picks its own part of a scanned surface.
// Works in the model's current frame (see Model.frame). In a wall frame X runs along the wall, Y up and Z outdoors.
import { BufferGeometry, Float32BufferAttribute, Group, Mesh, MeshStandardMaterial, PlaneGeometry, Uint32BufferAttribute, Uint8BufferAttribute, Vector3 } from "three";
import * as s from "clay/modeling";
import { clamp, noise2, Rng, smooth } from "../../src/world/noise";
import { Batch, Model, Tint, vary } from "./kit";
import { SCAN, WALL } from "./scan";

const P = new Vector3(), Q = new Vector3(), N = new Vector3(), E = new Vector3(), F = new Vector3(), T = new Vector3(), X = new Vector3(), Z = new Vector3();

export function times(t: Tint, k: number): Tint { return { r: t.r * k, g: t.g * k, b: t.b * k }; }
export function mixTint(a: Tint, b: Tint, f: number): Tint { return { r: a.r + (b.r - a.r) * f, g: a.g + (b.g - a.g) * f, b: a.b + (b.b - a.b) * f }; }
export function dye(a: Tint, b: Tint): Tint { return { r: a.r * b.r, g: a.g * b.g, b: a.b * b.b }; }
const rgb = (r: number, g: number, b: number): Tint => ({ r, g, b });

// ---- Sheets ------------------------------------------------------------------------------------------------------------

/**
 * A sheet through rows x cols points (x, y, z triples in the working frame) with smooth normals. Rows run up and columns to the
 * right as seen from its front; `flip` turns the front round. `keep` can leave cells out.
 */
export function plate(m: Model, look: string, rows: number, cols: number, pos: number[], uv: number[], tint: Tint[], flip: boolean, lift = 0, keep?: (row: number, col: number) => boolean): void {
    const b = m.batch(look), base = b.pos.length / 3, at = (i: number, j: number): number => (i * cols + j) * 3;
    for (let i = 0; i < rows; i++) {
        for (let j = 0; j < cols; j++) {
            const l = at(i, Math.max(0, j - 1)), r = at(i, Math.min(cols - 1, j + 1)), d = at(Math.max(0, i - 1), j), u = at(Math.min(rows - 1, i + 1), j), o = at(i, j);
            E.set(pos[r] - pos[l], pos[r + 1] - pos[l + 1], pos[r + 2] - pos[l + 2]);
            F.set(pos[u] - pos[d], pos[u + 1] - pos[d + 1], pos[u + 2] - pos[d + 2]);
            N.crossVectors(E, F);
            const len = N.length();
            if (len < 1e-9) N.set(0, 1, 0);
            else N.multiplyScalar((flip ? -1 : 1) / len);
            m.dir(N.x, N.y, N.z, Q);
            m.point(pos[o], pos[o + 1], pos[o + 2], P);
            b.add(P, Q, uv[(i * cols + j) * 2], uv[(i * cols + j) * 2 + 1], tint[i * cols + j], lift);
        }
    }
    for (let i = 0; i < rows - 1; i++) {
        for (let j = 0; j < cols - 1; j++) {
            if (keep !== undefined && !keep(i, j)) continue;
            const a = base + i * cols + j;
            if (flip) b.idx.push(a, a + cols, a + 1, a + 1, a + cols, a + cols + 1);
            else b.idx.push(a, a + 1, a + cols, a + 1, a + cols + 1, a + cols);
        }
    }
}

/** Evenly spaced lines from a to b, with extra lines where asked. */
export function lines(a: number, b: number, step: number, extra: number[] = []): number[] {
    const out: number[] = [a, b];
    for (const e of extra) if (e > a + 0.004 && e < b - 0.004) out.push(e);
    out.sort((p, q) => p - q);
    const all: number[] = [];
    for (let i = 0; i < out.length - 1; i++) {
        if (i > 0 && out[i] - all[all.length - 1] < 0.004) continue;
        const n = Math.max(1, Math.round((out[i + 1] - out[i]) / step));
        for (let k = 0; k < n; k++) all.push(out[i] + ((out[i + 1] - out[i]) * k) / n);
    }
    all.push(b);
    return all;
}

// ---- Stone -------------------------------------------------------------------------------------------------------------

type Stone = { x: number; y: number; w: number; h: number; pts: number[]; rect: number[]; like: number[] };
/** Outlines run anticlockwise, whichever way the scan gave them. */
function anticlockwise(p: number[]): number[] {
    const n = p.length / 2, out: number[] = [];
    let area = 0;
    for (let i = 0; i < n; i++) area += p[i * 2] * p[((i + 1) % n) * 2 + 1] - p[((i + 1) % n) * 2] * p[i * 2 + 1];
    for (let i = 0; i < n; i++) {
        const k = area > 0 ? i : n - 1 - i;
        out.push(p[k * 2], p[k * 2 + 1]);
    }
    return out;
}
const stones: Stone[] = SCAN.map((q): Stone => ({ x: q[0][0], y: q[0][1], w: q[0][2], h: q[0][3], pts: anticlockwise(q[1]), rect: q[2], like: [] }));
for (const a of stones) {
    const order = stones.map((b, i): number[] => [i, Math.abs(Math.log(a.w / b.w)) + 1.3 * Math.abs(Math.log(a.h / b.h))]);
    order.sort((p, q) => p[1] - q[1]);
    a.like = order.slice(0, 12).map((q): number => q[0]);
}
const large = stones.filter((q) => q.w * q.h > 0.034 && q.w < q.h * 3);
const faces = stones.filter((q) => q.rect[2] > 0.13 && q.rect[3] > 0.055);

/** One scanned stone, standing `high` off the wall face at z. */
function boulder(m: Model, q: Stone, x: number, y: number, z: number, sx: number, sy: number, high: number, t: Tint, flip: boolean): void {
    const b = m.batch("rubble"), r = m.rng, n = q.pts.length / 2, side = flip ? -1 : 1;
    const tx = r.spread(0.5), ty = r.spread(0.5);
    const ring: number[][] = [[], []];
    for (let k = 0; k < 2; k++) {
        for (let i = 0; i < n; i++) {
            const px = q.pts[i * 2], py = q.pts[i * 2 + 1], l = Math.hypot(px, py) + 1e-6;
            // The rim takes a thumb's width of mortar with it, so the joint around the stone is the scan's own.
            const grow = k === 0 ? 0.009 : -Math.min(0.016, l * 0.24);
            const ux = px + (px / l) * grow, uy = py + (py / l) * grow;
            const wx = ux * sx * side, wy = uy * sy;
            const h = k === 0 ? 0.0015 : high * (0.72 + 0.45 * ((ux / q.w) * tx + (uy / q.h) * ty));
            m.point(x + wx, y + wy, z + h, P);
            const out = k === 0 ? 1.15 : 0.42;
            N.set((px / l) * out * side, (py / l) * out, 1).normalize();
            m.dir(N.x, N.y, N.z, Q);
            ring[k].push(b.add(P, Q, q.x + ux, q.y + uy, t, 0.012));
        }
    }
    m.point(x, y, z + high * 1.02, P);
    m.dir(0, 0, 1, Q);
    const mid = b.add(P, Q, q.x, q.y, t, 0.012);
    for (let i = 0; i < n; i++) {
        const j = (i + 1) % n, a = ring[0][i], c = ring[0][j], d = ring[1][i], e = ring[1][j];
        if (flip) b.idx.push(a, e, c, a, d, e, d, mid, e);
        else b.idx.push(a, c, e, a, e, d, d, e, mid);
    }
}

/** An opening: its middle, width and height in the wall frame. */
export type Gap = { x: number; y: number; w: number; h: number; arch: boolean; rise: number };
/** `rise` is the height of the arch above its springing: half the width makes it round. */
export function gap(x: number, y: number, w: number, h: number, arch = false, rise = w / 2): Gap { return { x, y, w, h, arch, rise }; }
function within(g: Gap, x: number, y: number, grow: number): boolean {
    const dx = Math.abs(x - g.x), top = g.y + g.h / 2;
    if (dx > g.w / 2 + grow || y < g.y - g.h / 2 - grow) return false;
    if (!g.arch) return y < top + grow;
    const spring = top - g.rise;
    return y < spring || (dx / (g.w / 2 + grow)) ** 2 + ((y - spring) / (g.rise + grow)) ** 2 < 1;
}

export type Rubble = {
    gaps?: Gap[]; top?: (x: number) => number; bottom?: (x: number) => number;
    /** Height of the ground at the wall's foot; big stones sit there and damp climbs from it. Leave out for a wall that starts higher up. */
    foot?: number; relief?: number; shade?: (x: number, y: number) => Tint; ends?: number; bare?: boolean;
    /** Only stones above this height and of at least this area (square metres) stand out for real; the rest stay in the surface. */
    dry?: number; least?: number;
};

/** A rubble wall face from x0 to x1 and y0 to y1 at depth z: the scanned wall, with its larger stones swapped about and standing out for real. */
export function rubble(m: Model, x0: number, x1: number, y0: number, y1: number, z: number, t: Tint, o: Rubble = {}): void {
    const r = m.rng, u0 = r.next() * WALL, v0 = r.next() * WALL, seed = r.next() * 60, gaps = o.gaps ?? [], relief = o.relief ?? 1;
    const top = o.top ?? ((): number => y1), low = o.bottom ?? ((): number => y0);
    const bulge = (x: number, y: number): number => (0.016 * noise2(x * 0.8 + seed, y * 0.9 + seed) - 0.01) * smooth(x0, x0 + 0.4, x) * smooth(x1, x1 - 0.4, x);
    const tone = (x: number, y: number): Tint => {
        const k = 1 + 0.11 * noise2(x * 0.5 + seed, y * 0.6) + 0.07 * noise2(x * 1.7, y * 1.9 + seed);
        let c = rgb(k, k, k);
        if (o.foot !== undefined) {
            // Rain splashes back off the ground and the lowest courses never quite dry.
            const wet = smooth(0.75, 0.02, y - o.foot + 0.22 * noise2(x * 1.3 + seed, 4.4));
            c = dye(c, mixTint(rgb(1, 1, 1), rgb(0.66, 0.68, 0.52), wet * 0.8));
        }
        if (o.shade !== undefined) c = dye(c, o.shade(x, y));
        return dye(t, c);
    };
    // The face itself.
    const ex: number[] = [], ey: number[] = [];
    for (const g of gaps) {
        ex.push(g.x - g.w / 2, g.x + g.w / 2);
        ey.push(g.y - g.h / 2, g.y + g.h / 2);
        if (g.arch) {
            const n = Math.max(8, Math.round(g.w / 0.2)), q = Math.max(5, Math.round(g.rise / 0.2));
            for (let k = 1; k < n; k++) ex.push(g.x - g.w / 2 + (g.w * k) / n);
            for (let k = 0; k < q; k++) ey.push(g.y + g.h / 2 - g.rise + (g.rise * k) / q);
        }
    }
    const xs = lines(x0, x1, 0.42, ex), ys = lines(y0, y1, 0.42, ey), pos: number[] = [], uv: number[] = [], col: Tint[] = [];
    for (const yy of ys) for (const x of xs) {
        const y = clamp(yy, low(x), top(x));
        pos.push(x, y, z + bulge(x, y));
        uv.push(x + u0, y + v0);
        col.push(tone(x, y));
    }
    plate(m, "rubble", ys.length, xs.length, pos, uv, col, false, 0.035, (i, j) => {
        const cx = (xs[j] + xs[j + 1]) / 2, cy = (ys[i] + ys[i + 1]) / 2;
        if (ys[i] > Math.max(top(xs[j]), top(xs[j + 1])) - 0.005 || ys[i + 1] < Math.min(low(xs[j]), low(xs[j + 1])) + 0.005) return false;
        for (const g of gaps) if (within(g, cx, cy, 0.02)) return false;
        return true;
    });
    if (o.bare === true) return;
    const end = o.ends ?? 0.16;
    const clear = (x: number, y: number, w: number, h: number): boolean => {
        if (x - w / 2 < x0 + end || x + w / 2 > x1 - end) return false;
        for (const e of [-0.5, 0, 0.5]) {
            if (y + h * 0.5 > top(x + e * w) - 0.01 || y - h * 0.5 < low(x + e * w) - 0.02) return false;
            for (const f of [-0.5, 0, 0.5]) for (const g of gaps) if (within(g, x + e * w, y + f * h, 0.1)) return false;
        }
        return true;
    };
    // Its larger stones, about half of them changed for another of like size, so no two stretches of wall match.
    for (let ty = Math.floor((y0 + v0) / WALL); ty <= Math.floor((y1 + v0) / WALL); ty++) {
        for (let tx = Math.floor((x0 + u0) / WALL); tx <= Math.floor((x1 + u0) / WALL); tx++) {
            for (const q of stones) {
                const x = q.x + tx * WALL - u0, y = q.y + ty * WALL - v0;
                if (x < x0 || x > x1 || y < Math.max(y0, o.dry ?? -1e9) || y > y1 || q.w * q.h < (o.least ?? 0)) continue;
                const swap = r.chance(0.62), p = swap ? stones[q.like[r.int(q.like.length)]] : q, big = r.next();
                const sx = swap ? clamp((q.w / p.w) * 1.03, 0.75, 1.4) : 1, sy = swap ? clamp((q.h / p.h) * 1.03, 0.75, 1.4) : 1;
                if (!clear(x, y, q.w, q.h) || (o.foot !== undefined && y + q.h < o.foot - 0.12)) continue;
                boulder(m, p, x, y, z + bulge(x, y), sx, sy, (0.008 + 0.02 * big * big) * relief, vary(tone(x, y), r, 0.13), swap && r.chance(0.5));
            }
        }
    }
    if (o.foot === undefined) return;
    // Boulders along the foot.
    let x = x0 + end + 0.05;
    while (x < x1 - end - 0.2) {
        const p = large[r.int(large.length)], w = r.range(0.42, 0.78), h = clamp((w * p.h) / p.w, 0.24, 0.42) * r.range(0.9, 1.15), y = o.foot + h * r.range(0.12, 0.42);
        if (x + w > x1 - end) break;
        if (r.chance(0.8) && clear(x + w / 2, y, w, h * 0.9)) boulder(m, p, x + w / 2, y, z + bulge(x, y), w / p.w, h / p.h, r.range(0.03, 0.065) * relief, vary(tone(x, y), r, 0.12), r.chance(0.5));
        x += w * r.range(0.96, 1.12);
    }
}

/** Part of the scan that suits a cut face of this size: [middle u, middle v, width, height]. */
function dressing(r: Rng, w: number, h: number): number[] {
    let best = faces[0], least = 1e9;
    for (let i = 0; i < 9; i++) {
        const q = faces[r.int(faces.length)], miss = Math.abs(Math.log(w / h / (q.rect[2] / q.rect[3]))) + 0.7 * Math.max(0, Math.log(w / q.rect[2]) - 0.35) + r.next() * 0.25;
        if (miss < least) {
            least = miss;
            best = q;
        }
    }
    return best.rect;
}

/**
 * Cut stone with worn edges. `place` takes its own metres (length x, height y, depth z, from its middle) to the working frame and may bend them.
 * `sides` names the faces that can be seen: f front (+z), k back, l left, r right, t top, b bottom. `plain` uses natural rock instead of a wall
 * stone's face, for slabs and steps.
 */
export function cut(m: Model, w: number, h: number, d: number, round: number, t: Tint, sides: string, plain: boolean, place: (x: number, y: number, z: number, out: Vector3) => void): void {
    const b = m.batch("rubble"), r = m.rng, half = [w / 2, h / 2, d / 2], rr = Math.min(round, half[0] * 0.8, half[1] * 0.8, half[2] * 0.8), seed = r.next() * 70;
    const p = [0, 0, 0], q = [0, 0, 0], a = new Vector3(), c = new Vector3(), e1 = new Vector3(), e2 = new Vector3();
    const rough = Math.min(0.012, rr * 0.45);
    for (const side of [...sides]) {
        // Axis to the right, axis up and axis outwards for each face, with their signs.
        const ax = side === "l" || side === "r" ? 2 : 0, ay = side === "t" || side === "b" ? 2 : 1, az = side === "l" || side === "r" ? 0 : side === "t" || side === "b" ? 1 : 2;
        const sx = side === "k" || side === "r" ? -1 : 1, sy = side === "t" ? -1 : 1, sz = side === "f" || side === "r" || side === "t" ? 1 : -1;
        const hu = half[ax], hv = half[ay];
        const us = lines(-hu, hu, 0.3, [-hu + rr, hu - rr]), vs = lines(-hv, hv, 0.3, [-hv + rr, hv - rr]);
        const rock = plain || hu > 0.36, patch = dressing(r, hu * 2, hv * 2), ou = 64 + r.next() * 3, ov = r.next() * 3, turn = r.chance(0.5) ? -1 : 1;
        const base = b.pos.length / 3;
        for (const v of vs) for (const u of us) {
            p[ax] = u * sx;
            p[ay] = v * sy;
            p[az] = half[az] * sz;
            let l = 0;
            for (let k = 0; k < 3; k++) {
                q[k] = clamp(p[k], -(half[k] - rr), half[k] - rr);
                l += (p[k] - q[k]) ** 2;
            }
            l = Math.sqrt(l);
            const knock = rough * (noise2(p[0] * 5 + seed, p[1] * 6 + p[2] * 4) + 0.6 * noise2(p[2] * 7 + seed, p[0] * 9 + p[1] * 3));
            const nx = (p[0] - q[0]) / l, ny = (p[1] - q[1]) / l, nz = (p[2] - q[2]) / l;
            place(q[0] + nx * (rr + knock), q[1] + ny * (rr + knock), q[2] + nz * (rr + knock), a);
            // The normal comes from two steps along the surface, so it stays true where `place` leans or bends the stone.
            const k = Math.abs(nx) > 0.9 ? 1 : 0, tx = k === 0 ? 1 - nx * nx : -nx * ny, ty = k === 0 ? -nx * ny : 1 - ny * ny, tz = k === 0 ? -nx * nz : -ny * nz, x0 = q[0] + nx * (rr + knock), y0 = q[1] + ny * (rr + knock), z0 = q[2] + nz * (rr + knock);
            place(x0 + tx * 0.01, y0 + ty * 0.01, z0 + tz * 0.01, e1);
            place(x0 + (ny * tz - nz * ty) * 0.01, y0 + (nz * tx - nx * tz) * 0.01, z0 + (nx * ty - ny * tx) * 0.01, e2);
            c.crossVectors(e1.sub(a), e2.sub(a)).normalize();
            if (c.lengthSq() < 0.5) c.set(nx, ny, nz);
            m.point(a.x, a.y, a.z, P);
            m.dir(c.x, c.y, c.z, Q);
            if (rock) b.add(P, Q, ou + u, ov + v, t, 0.012);
            else b.add(P, Q, patch[0] + (u / hu) * patch[2] * 0.49 * turn, patch[1] + (v / hv) * patch[3] * 0.49, t, 0.012);
        }
        for (let i = 0; i < vs.length - 1; i++) for (let j = 0; j < us.length - 1; j++) {
            const k = base + i * us.length + j;
            b.idx.push(k, k + 1, k + us.length, k + 1, k + us.length + 1, k + us.length);
        }
    }
}

/** Cut stone standing square in the working frame, optionally turned about Y and tipped along its length. */
export function ashlar(m: Model, x: number, y: number, z: number, w: number, h: number, d: number, t: Tint, sides: string, o: { round?: number; plain?: boolean; turn?: number; tip?: number } = {}): void {
    const c = Math.cos(o.turn ?? 0), n = Math.sin(o.turn ?? 0), ct = Math.cos(o.tip ?? 0), st = Math.sin(o.tip ?? 0);
    cut(m, w, h, d, o.round ?? 0.022, vary(t, m.rng, 0.13), sides, o.plain ?? false, (a, b, e, out) => {
        const ax = a * ct - b * st, ay = a * st + b * ct;
        out.set(x + ax * c + e * n, y + ay, z - ax * n + e * c);
    });
}

/** Long and short stones up the four corners of a rectangle, faces just proud of the walls. Works in the model frame. */
export function quoins(m: Model, w: number, d: number, y0: number, y1: number, t: Tint, shade?: (y: number) => number, only?: number[]): void {
    const r = m.rng;
    for (let c = 0; c < 4; c++) {
        if (only !== undefined && !only.includes(c)) continue;
        const ex = c === 0 || c === 3 ? 1 : -1, ez = c < 2 ? 1 : -1, faces = (ez > 0 ? "f" : "k") + (ex > 0 ? "r" : "l");
        // Mortar behind the joints, a few millimetres back.
        for (let k = 0, n = Math.max(1, Math.round((y1 - y0) / 0.8)); k < n; k++) {
            const a = y0 + ((y1 - y0) * k) / n, b = y0 + ((y1 - y0) * (k + 1)) / n, q = times(t, (shade === undefined ? 1 : shade((a + b) / 2)) * 1.12);
            cut(m, 0.34, b - a + 0.006, 0.34, 0.003, q, faces, true, (px, py, pz, out) => out.set(ex * (w / 2 + 0.005 - 0.17) + px, (a + b) / 2 + py, ez * (d / 2 + 0.005 - 0.17) + pz));
        }
        let y = y0, k = c;
        while (y < y1 - 0.02) {
            let h = r.range(0.2, 0.34);
            if (y1 - y - h < 0.14) h = y1 - y;
            const long = r.range(0.46, 0.68), short = r.range(0.26, 0.34), lx = k % 2 === 0 ? long : short, lz = k % 2 === 0 ? short : long, out = 0.012 + r.next() * 0.012;
            const q = times(t, (shade === undefined ? 1 : shade(y + h / 2)) * 1.04);
            ashlar(m, ex * (w / 2 + out - lx / 2), y + h / 2, ez * (d / 2 + out - lz / 2), lx, h - 0.01, lz, q, faces + (y1 - y - h < 0.05 ? "t" : ""), { round: 0.02 });
            y += h;
            k++;
        }
    }
}

/** Cut stone round an opening in a wall frame: jambs, then a lintel, an arch of wedge stones or a timber head. `z` is the wall's face, `deep` the reveal. */
export function surround(m: Model, g: Gap, z: number, deep: number, t: Tint, o: { sill?: boolean; head?: "stone" | "none"; ring?: number } = {}): void {
    const r = m.rng, left = g.x - g.w / 2, right = g.x + g.w / 2, low = g.y - g.h / 2, top = g.y + g.h / 2, spring = g.arch ? top - g.rise : top;
    const face = z + 0.016, back = face - deep;
    // Mortar bed behind the cut stones, so no daylight shows between them.
    const bed: number[] = [], buv: number[] = [], btone: Tint[] = [], round: number[][] = [[left - 0.016, low], [left - 0.016, spring]];
    if (g.arch) for (let i = 1; i < 10; i++) round.push([g.x - Math.cos((i / 10) * Math.PI) * (g.w / 2 + 0.016), spring + Math.sin((i / 10) * Math.PI) * (g.rise + 0.016)]);
    round.push([right + 0.016, spring], [right + 0.016, low]);
    let run = 0;
    for (const q of [back, face - 0.03]) {
        run = 0;
        for (let i = 0; i < round.length; i++) {
            if (i > 0) run += Math.hypot(round[i][0] - round[i - 1][0], round[i][1] - round[i - 1][1]);
            bed.push(round[i][0], round[i][1], q);
            buv.push(run + 0.4, q);
            btone.push(times(t, 0.8));
        }
    }
    plate(m, "rubble", 2, round.length, bed, buv, btone, false, 0.02);
    for (const e of [-1, 1]) {
        let y = low, k = e > 0 ? 0 : 1;
        while (y < spring - 0.03) {
            let h = r.range(0.2, 0.32);
            if (spring - y - h < 0.12) h = spring - y;
            const w = k % 2 === 0 ? r.range(0.3, 0.42) : r.range(0.17, 0.23);
            ashlar(m, e < 0 ? left - w / 2 : right + w / 2, y + h / 2, (face + back) / 2, w, h - 0.01, deep, t, e < 0 ? "fr" : "fl", { round: 0.02 });
            y += h;
            k++;
        }
    }
    if (g.arch) voussoirs(m, g.x, spring, g.w / 2, g.rise, o.ring ?? 0.27, face, deep, t, Math.max(7, Math.round(g.w * 4.6) | 1));
    else if (o.head !== "none") ashlar(m, g.x, top + 0.13, (face + back) / 2, g.w + 0.5, 0.27, deep, t, "fb", { round: 0.024 });
    if (o.sill === true) ashlar(m, g.x, low - 0.06, face - deep / 2 + 0.05, g.w + 0.34, 0.13, deep + 0.05, t, "ftlr", { round: 0.02 });
}

/** Wedge stones round a half ring, touching each other. (cx, cy) is the middle of the springing line, `face` the plane of the front. */
export function voussoirs(m: Model, cx: number, cy: number, rx: number, ry: number, thick: number, face: number, deep: number, t: Tint, count: number, sides = "fb"): void {
    for (let i = 0; i < count; i++) {
        const a0 = Math.PI * (1 - i / count), a1 = Math.PI * (1 - (i + 1) / count), key = i === (count - 1) / 2 ? 1.12 : 1 + m.rng.spread(0.07), th = thick * key;
        const len = (Math.hypot(rx * Math.cos(a0) - rx * Math.cos(a1), ry * Math.sin(a0) - ry * Math.sin(a1)) * (1 + (0.5 * th) / Math.min(rx, ry)));
        cut(m, len, th, deep, 0.018, vary(t, m.rng, 0.14), sides, false, (x, y, z, out) => {
            const a = a0 + (a1 - a0) * (0.5 + (x / len) * 0.985), k = (y / th + 0.5) * th;
            out.set(cx + Math.cos(a) * (rx + k), cy + Math.sin(a) * (ry + k), face - deep / 2 + z);
        });
    }
}

// ---- Timber ------------------------------------------------------------------------------------------------------------

/** Strips of the timber sheet (assets/textures/oak.png), 18.75 cm wide and 3 m long each. */
export const BEAM = [0, 1, 2, 3, 4, 5], BOARD = [6, 7, 8, 9, 10, 11], LOG = [12, 13], CLEFT = [14, 6, 7, 8, 10, 11, 9];
const END = 15, SHEET = 3;
const across = (strip: number, f: number): number => (strip + 0.05 + 0.9 * f) / 16;

export type Hewn = { set?: number[]; wane?: number; ends?: string; back?: boolean; taper?: number; wander?: number; step?: number; tone?: (k: number) => number };

/**
 * Hewn timber through the points `p` (x, y, z triples in the working frame), `w` across and `d` deep. Its broad face looks along (fx, fy, fz).
 * `ends` names the ends that show: "a", "b" or both. `back` false leaves out the face against the wall.
 */
export function hewn(m: Model, p: number[], w: number, d: number, t: Tint, fx: number, fy: number, fz: number, o: Hewn = {}): void {
    const r = m.rng, b = m.batch("oak"), tone = vary(t, r, 0.13), seed = r.next() * 90, set = o.set ?? BEAM, wander = o.wander ?? 1;
    // Points close enough together to carry the timber's slight unevenness.
    const c: number[] = [], run: number[] = [0], step = o.step ?? 0.8, n0 = p.length / 3;
    for (let i = 0; i < n0 - 1; i++) {
        const l = Math.hypot(p[i * 3 + 3] - p[i * 3], p[i * 3 + 4] - p[i * 3 + 1], p[i * 3 + 5] - p[i * 3 + 2]), k = Math.max(1, Math.round(l / step));
        for (let j = i === 0 ? 0 : 1; j <= k; j++) for (let q = 0; q < 3; q++) c.push(p[i * 3 + q] + ((p[i * 3 + 3 + q] - p[i * 3 + q]) * j) / k);
    }
    const rings = c.length / 3;
    for (let i = 1; i < rings; i++) run.push(run[i - 1] + Math.hypot(c[i * 3] - c[i * 3 - 3], c[i * 3 + 1] - c[i * 3 - 2], c[i * 3 + 2] - c[i * 3 - 1]));
    const length = run[rings - 1];
    // Each side of the timber takes its own strip of the sheet, at true scale while it is narrower than the strip.
    const strip = [0, 1, 2, 3].map((): number => set[r.int(set.length)]), shift = [0, 1, 2, 3].map((): number => r.next()), v0 = [0, 1, 2, 3].map((): number => r.next());
    const wane = o.wane ?? Math.min(0.022, Math.min(w, d) * 0.16);
    const eight = new Array<number>(16).fill(0), idx: number[][] = [];
    for (let i = 0; i < rings; i++) {
        const a = Math.max(0, i - 1), e = Math.min(rings - 1, i + 1), k = run[i] / Math.max(length, 1e-6);
        T.set(c[e * 3] - c[a * 3], c[e * 3 + 1] - c[a * 3 + 1], c[e * 3 + 2] - c[a * 3 + 2]).normalize();
        Z.set(fx, fy, fz);
        X.crossVectors(T, Z).normalize();
        Z.crossVectors(X, T).normalize();
        const fat = 1 - (o.taper ?? 0) * k, edge = i === 0 || i === rings - 1 ? 0 : 1;
        const hw = w * 0.5 * fat * (1 + 0.05 * noise2(run[i] * 1.6 + seed, 1.7) * wander), hd = d * 0.5 * fat * (1 + 0.05 * noise2(run[i] * 1.5 + seed, 8.1) * wander);
        const ox = edge * wander * 0.007 * noise2(run[i] * 1.1 + seed, 20.3), oz = edge * wander * 0.004 * noise2(run[i] * 1.2 + seed, 31.9);
        const g = (q: number): number => Math.min(hw * 0.6, hd * 0.6, wane * (1 + 1.1 * noise2(run[i] * 2.1 + seed, q * 7.7)));
        const g0 = g(1), g1 = g(2), g2 = g(3), g3 = g(4);
        eight[0] = -hw + g3; eight[1] = hd;
        eight[2] = hw - g0; eight[3] = hd;
        eight[4] = hw; eight[5] = hd - g0;
        eight[6] = hw; eight[7] = -hd + g1;
        eight[8] = hw - g1; eight[9] = -hd;
        eight[10] = -hw + g2; eight[11] = -hd;
        eight[12] = -hw; eight[13] = -hd + g2;
        eight[14] = -hw; eight[15] = hd - g3;
        const ring: number[] = [], shade = times(tone, (o.tone === undefined ? 1 : o.tone(k)) * (1 + 0.07 * noise2(run[i] * 0.9 + seed, 3.1)));
        for (let q = 0; q < 8; q++) {
            const q1 = (q + 1) % 8, x0 = eight[q * 2], z0 = eight[q * 2 + 1], x1 = eight[q1 * 2], z1 = eight[q1 * 2 + 1], side = q >> 1, wide = side % 2 === 0 ? w : d, scale = Math.max(1, wide / 0.17);
            const share = Math.min(1, wide / (0.1875 * 0.9 * scale)), from = shift[side] * (1 - share), v = v0[side] + run[i] / (SHEET * scale);
            const nx = z1 - z0, nz = -(x1 - x0), l = Math.hypot(nx, nz) + 1e-9;
            m.dir((-X.x * nx - Z.x * nz) / l, (-X.y * nx - Z.y * nz) / l, (-X.z * nx - Z.z * nz) / l, Q);
            for (let h = 0; h < 2; h++) {
                const px = (h === 0 ? x0 : x1) + ox, pz = (h === 0 ? z0 : z1) + oz;
                m.point(c[i * 3] + X.x * px + Z.x * pz, c[i * 3 + 1] + X.y * px + Z.y * pz, c[i * 3 + 2] + X.z * px + Z.z * pz, P);
                const f = q % 2 === 0 ? h : 1 - h * 0.06;
                ring.push(b.add(P, Q, across(strip[side], from + share * f), v, shade, 0.01));
            }
        }
        idx.push(ring);
    }
    for (let i = 0; i < rings - 1; i++) for (let q = 0; q < 8; q++) {
        if (o.back === false && q === 4) continue;
        const a = idx[i][q * 2], e = idx[i][q * 2 + 1], f = idx[i + 1][q * 2], h = idx[i + 1][q * 2 + 1];
        b.idx.push(a, e, f, e, h, f);
    }
    // Sawn or axed ends.
    const ends = o.ends ?? "ab";
    for (let e = 0; e < 2; e++) {
        if (!ends.includes(e === 0 ? "a" : "b")) continue;
        const i = e === 0 ? 0 : rings - 1, j = e === 0 ? 1 : rings - 2, cell = r.int(16), cx = c[i * 3], cy = c[i * 3 + 1], cz = c[i * 3 + 2];
        T.set(cx - c[j * 3], cy - c[j * 3 + 1], cz - c[j * 3 + 2]).normalize();
        m.dir(T.x, T.y, T.z, Q);
        const big = Math.max(w, d) * 1.02, cap: number[] = [];
        Z.set(fx, fy, fz);
        X.crossVectors(T, Z).normalize();
        Z.crossVectors(X, T).normalize();
        m.point(cx, cy, cz, F);
        const pale = times(tone, 1.08);
        for (let q = 0; q < 8; q++) {
            const k = idx[i][q * 2];
            P.set(b.pos[k * 3], b.pos[k * 3 + 1], b.pos[k * 3 + 2]);
            E.copy(P).sub(F);
            // Back to the timber's own section for the ring pattern.
            m.dir(X.x, X.y, X.z, N);
            const px = E.dot(N) / big + 0.5;
            m.dir(Z.x, Z.y, Z.z, N);
            const pz = E.dot(N) / big + 0.5;
            cap.push(b.add(P, Q, across(END, clamp(px, 0, 1)), (cell + 0.05 + 0.9 * clamp(pz, 0, 1)) / 16, pale, 0.01));
        }
        for (let q = 1; q < 7; q++) {
            if (e === 1) b.idx.push(cap[0], cap[q], cap[q + 1]);
            else b.idx.push(cap[0], cap[q + 1], cap[q]);
        }
    }
}

/** Straight timber from a to b, seen in the working frame. Same order of arguments as Model.beam. */
export function beam(m: Model, ax: number, ay: number, az: number, bx: number, by: number, bz: number, w: number, d: number, t: Tint, nx = 0, nz = 1, ny = 0, o: Hewn = {}): void {
    hewn(m, [ax, ay, az, bx, by, bz], w, d, t, nx, ny, nz, o);
}
/** Riven or sawn board. */
export function board(m: Model, ax: number, ay: number, az: number, bx: number, by: number, bz: number, w: number, d: number, t: Tint, nx = 0, nz = 1, ny = 0, o: Hewn = {}): void {
    hewn(m, [ax, ay, az, bx, by, bz], w, d, t, nx, ny, nz, { set: BOARD, wane: 0.004, step: 1.6, wander: 0.6, ...o });
}
/** Timber grown to a curve: bows `bow` metres to its own left on the way from a to b, all in the plane of the wall at depth z. */
export function crook(m: Model, ax: number, ay: number, bx: number, by: number, z: number, bow: number, w: number, d: number, t: Tint, o: Hewn = {}): void {
    const p: number[] = [], dx = bx - ax, dy = by - ay, l = Math.hypot(dx, dy), n = Math.max(3, Math.round(l / 0.24));
    for (let i = 0; i <= n; i++) {
        const u = i / n, k = Math.sin(u * Math.PI * 0.94) * bow;
        p.push(ax + dx * u - (dy / l) * k, ay + dy * u + (dx / l) * k, z);
    }
    hewn(m, p, w, d, t, 0, 0, 1, { step: 9, ...o });
}

/** Round log or pole through points, bark off. `sides` corners; its ends show their rings. */
export function log(m: Model, p: number[], d: number, t: Tint, o: { sides?: number; ends?: string; taper?: number; set?: number[]; knobby?: number } = {}): void {
    const r = m.rng, b = m.batch("oak"), n = o.sides ?? 8, tone = vary(t, r, 0.14), seed = r.next() * 80, set = o.set ?? LOG, strip = set[r.int(set.length)], v0 = r.next(), count = p.length / 3;
    const rows: number[][] = [];
    let run = 0;
    for (let i = 0; i < count; i++) {
        const a = Math.max(0, i - 1), e = Math.min(count - 1, i + 1);
        if (i > 0) run += Math.hypot(p[i * 3] - p[i * 3 - 3], p[i * 3 + 1] - p[i * 3 - 2], p[i * 3 + 2] - p[i * 3 - 1]);
        T.set(p[e * 3] - p[a * 3], p[e * 3 + 1] - p[a * 3 + 1], p[e * 3 + 2] - p[a * 3 + 2]).normalize();
        if (Math.abs(T.y) > 0.92) Z.set(1, 0, 0); else Z.set(0, 1, 0);
        X.crossVectors(T, Z).normalize();
        Z.crossVectors(X, T).normalize();
        const rad = d * 0.5 * (1 - (o.taper ?? 0) * (i / Math.max(1, count - 1))) * (1 + (o.knobby ?? 0.07) * noise2(run * 1.7 + seed, 2.2)), row: number[] = [];
        for (let k = 0; k <= n; k++) {
            const q = (k / n) * Math.PI * 2, cs = Math.cos(q), sn = Math.sin(q), f = 1 - Math.abs(((k / n + 0.25) % 1) * 2 - 1), swell = rad * (1 + 0.05 * noise2(cs * 1.4 + seed, sn * 1.4 + run));
            m.point(p[i * 3] + (X.x * cs + Z.x * sn) * swell, p[i * 3 + 1] + (X.y * cs + Z.y * sn) * swell, p[i * 3 + 2] + (X.z * cs + Z.z * sn) * swell, P);
            m.dir(X.x * cs + Z.x * sn, X.y * cs + Z.y * sn, X.z * cs + Z.z * sn, Q);
            // The strip runs out and back round the log, so it has no seam.
            row.push(b.add(P, Q, across(strip, 0.08 + 0.84 * f), v0 + run / SHEET, tone, 0.01));
        }
        rows.push(row);
    }
    for (let i = 0; i < count - 1; i++) for (let k = 0; k < n; k++) {
        const a = rows[i][k], c = rows[i][k + 1], e = rows[i + 1][k], f = rows[i + 1][k + 1];
        b.idx.push(a, e, c, c, e, f);
    }
    const ends = o.ends ?? "";
    for (let e = 0; e < 2; e++) {
        if (!ends.includes(e === 0 ? "a" : "b")) continue;
        const row = rows[e === 0 ? 0 : count - 1], i = e === 0 ? 0 : count - 1, j = e === 0 ? 1 : count - 2, cell = r.int(16), cap: number[] = [];
        T.set(p[i * 3] - p[j * 3], p[i * 3 + 1] - p[j * 3 + 1], p[i * 3 + 2] - p[j * 3 + 2]).normalize();
        m.dir(T.x, T.y, T.z, Q);
        for (let k = 0; k < n; k++) {
            const q = (k / n) * Math.PI * 2, o0 = row[k];
            P.set(b.pos[o0 * 3], b.pos[o0 * 3 + 1], b.pos[o0 * 3 + 2]);
            cap.push(b.add(P, Q, across(END, 0.5 + 0.47 * Math.cos(q)), (cell + 0.5 + 0.44 * Math.sin(q)) / 16, times(tone, 1.45), 0.01));
        }
        for (let k = 1; k < n - 1; k++) {
            if (e === 0) b.idx.push(cap[0], cap[k], cap[k + 1]);
            else b.idx.push(cap[0], cap[k + 1], cap[k]);
        }
    }
}

/** Oak pins that hold a joint, standing a little proud of the face at z. */
export function pegs(m: Model, x: number, y: number, z: number, dx: number, dy: number, t: Tint): void {
    const b = m.batch("oak"), r = m.rng;
    for (const e of [-1, 1]) {
        const cx = x + dx * e, cy = y + dy * e, high = r.range(0.004, 0.012), rad = r.range(0.011, 0.014), cap: number[] = [], rim: number[] = [], tone = times(t, r.range(0.75, 1.3)), cell = r.int(16);
        for (let i = 0; i < 6; i++) {
            const a = (i / 6) * Math.PI * 2 + 0.3, cs = Math.cos(a), sn = Math.sin(a);
            m.point(cx + cs * rad, cy + sn * rad, z + high, P);
            m.dir(0, 0, 1, Q);
            cap.push(b.add(P, Q, across(END, 0.5 + 0.2 * cs), (cell + 0.5 + 0.2 * sn) / 16, tone, 0.01));
            m.dir(cs, sn, 0, Q);
            rim.push(b.add(P, Q, across(1, 0.4 + 0.05 * i), 0.1, tone, 0.01));
            m.point(cx + cs * rad, cy + sn * rad, z - 0.012, P);
            rim.push(b.add(P, Q, across(1, 0.4 + 0.05 * i), 0.11, tone, 0.01));
        }
        for (let i = 1; i < 5; i++) b.idx.push(cap[0], cap[i], cap[i + 1]);
        for (let i = 0; i < 6; i++) {
            const j = (i + 1) % 6;
            b.idx.push(rim[i * 2], rim[i * 2 + 1], rim[j * 2], rim[j * 2], rim[i * 2 + 1], rim[j * 2 + 1]);
        }
    }
}

// ---- Daub --------------------------------------------------------------------------------------------------------------

/** How a daubed wall has fared. `worn` 0 to 4 grows the places where the limewash has gone; 9 is bare clay, coloured by its tint. */
export type Daub = { worn?: number; foot?: number; shade?: (x: number, y: number) => Tint; top?: (x: number) => number; hole?: number[]; cell?: number; swell?: number; sink?: number };

/**
 * One daubed panel at depth z, pressed in at its edges and swollen in the middle. `foot` is the height of the splash line's zero; leave it out
 * for walls the rain cannot splash. `hole` [x, y, radius] opens the panel on its wattle.
 */
export function daub(m: Model, x0: number, x1: number, y0: number, y1: number, z: number, t: Tint, o: Daub = {}): void {
    const r = m.rng, seed = r.next() * 60, worn = o.worn ?? 1, top = o.top ?? ((): number => y1), hole = o.hole;
    if (x1 - x0 < 0.03 || y1 - y0 < 0.03) return;
    const cell = o.cell ?? 0.24, sink = o.sink ?? 0.014, swell = o.swell ?? 0.014, e = Math.min(0.05, (x1 - x0) * 0.25, (y1 - y0) * 0.25);
    const xs = lines(x0, x1, hole !== undefined ? 0.055 : cell, [x0 + e, x1 - e]), ys = lines(y0, y1, hole !== undefined ? 0.055 : cell, [y0 + e, y1 - e]), pos: number[] = [], uv: number[] = [], col: Tint[] = [];
    // Whole hundreds in u carry the wear to the shader; v is the height above the splash line.
    const u0 = 25 + r.next() * 50 + 100 * worn, foot = o.foot ?? -30, tone = vary(t, r, 0.05);
    const reach = (a: number): number => hole === undefined ? 0 : hole[2] * (1 + 0.4 * noise2(Math.cos(a) * 1.3 + seed, Math.sin(a) * 1.3) + 0.22 * noise2(Math.cos(a) * 3.4 + seed, Math.sin(a) * 3.4 + 7));
    const gone = (x: number, y: number): boolean => hole !== undefined && Math.hypot(x - hole[0], y - hole[1]) < reach(Math.atan2(y - hole[1], x - hole[0]));
    for (const yy of ys) for (const x of xs) {
        const y = Math.min(yy, top(x)), high = top(x) - y;
        const rim = Math.min(smooth(0, 0.09, x - x0), smooth(0, 0.09, x1 - x), smooth(0, 0.09, y - y0), smooth(0, 0.09, high));
        const mid = Math.min(1, (x - x0) / 0.5, (x1 - x) / 0.5, (y - y0) / 0.5, high / 0.5);
        let px = x, py = y;
        if (hole !== undefined && gone(x, y) && Math.hypot(x - hole[0], y - hole[1]) > reach(Math.atan2(y - hole[1], x - hole[0])) - 0.075) {
            const a = Math.atan2(y - hole[1], x - hole[0]);
            px = hole[0] + Math.cos(a) * reach(a);
            py = hole[1] + Math.sin(a) * reach(a);
        }
        pos.push(px, py, z - sink * (1 - rim) + swell * mid * (0.6 + 0.8 * noise2(x * 1.4 + seed, y * 1.5 + seed)) + 0.004 * noise2(x * 4.3 + seed, y * 4.1));
        uv.push(x + u0, y - foot);
        col.push(o.shade === undefined ? tone : dye(tone, o.shade(x, y)));
    }
    const keep = (i: number, j: number): boolean => ys[i] < Math.max(top(xs[j]), top(xs[j + 1])) - 0.004 && !gone((xs[j] + xs[j + 1]) / 2, (ys[i] + ys[i + 1]) / 2);
    plate(m, "daub", ys.length, xs.length, pos, uv, col, false, 0.02, keep);
    if (hole === undefined) return;
    // The broken edge shows how thick the clay is.
    const b = m.batch("daub"), clay = rgb(0.2, 0.135, 0.075), deep = 0.045, n = xs.length;
    const lip = (a: number, c: number, nx: number, ny: number): void => {
        const k = [0, 0, 0, 0];
        for (let q = 0; q < 4; q++) {
            const v = q === 0 || q === 3 ? a : c, back = q > 1 ? deep : 0;
            m.point(pos[v * 3] + (q > 1 ? -nx * 0.012 : 0), pos[v * 3 + 1] + (q > 1 ? -ny * 0.012 : 0), pos[v * 3 + 2] - back, P);
            m.dir(nx, ny, 0.25, Q).normalize();
            k[q] = b.add(P, Q, pos[v * 3] + pos[v * 3 + 1] + 950, 30 + back * 3, clay, 0.01);
        }
        b.idx.push(k[0], k[2], k[1], k[0], k[3], k[2]);
    };
    for (let i = 0; i < ys.length - 1; i++) for (let j = 0; j < n - 1; j++) {
        if (keep(i, j)) continue;
        const a = i * n + j;
        if (j > 0 && keep(i, j - 1)) lip(a + n, a, 1, 0);
        if (j < n - 2 && keep(i, j + 1)) lip(a + 1, a + n + 1, -1, 0);
        if (i > 0 && keep(i - 1, j)) lip(a, a + 1, 0, 1);
        if (i < ys.length - 2 && keep(i + 1, j)) lip(a + n + 1, a + n, 0, -1);
    }
    wattling(m, hole[0] - hole[2] * 1.7, hole[0] + hole[2] * 1.7, Math.max(y0, hole[1] - hole[2] * 1.6), Math.min(y1, hole[1] + hole[2] * 1.6), z - 0.036);
}

/** Hazel rods woven round upright staves, with clay still caught between them. `half` gives half the width left at a height, for gables. */
export function wattling(m: Model, x0: number, x1: number, y0: number, y1: number, z: number, t: Tint = rgb(0.44, 0.34, 0.225), half?: (y: number) => number): void {
    const r = m.rng, n = Math.max(2, Math.round((x1 - x0) / 0.24)), step = (x1 - x0) / n;
    for (let i = 0; i <= n; i++) {
        const x = x0 + i * step;
        let top = y1;
        if (half !== undefined) while (top > y0 && half(top) < Math.abs(x)) top -= 0.04;
        if (top - y0 > 0.1) log(m, [x, y0, z, x + r.spread(0.01), top, z], 0.034, t, { sides: 6, set: BEAM });
    }
    const rows = Math.floor((y1 - y0) / 0.028);
    for (let k = 0; k < rows; k++) {
        const p: number[] = [], y = y0 + (k + 0.5) * 0.028, lim = half === undefined ? 1e9 : half(y);
        for (let i = 0; i <= n * 2; i++) {
            const x = x0 + (i * step) / 2;
            if (Math.abs(x) <= lim) p.push(x, y + r.spread(0.005), z + (i % 2 === 1 ? 0 : ((i / 2 + k) % 2 === 0 ? 1 : -1) * 0.022));
        }
        if (p.length > 5) log(m, p, r.range(0.015, 0.024), times(t, r.range(0.7, 1.5)), { sides: 5, set: BEAM, knobby: 0.15 });
    }
    if (half !== undefined) return;
    const pos: number[] = [], uv: number[] = [], col: Tint[] = [];
    for (const y of [y0, y1]) for (const x of [x0, x1]) {
        pos.push(x, y, z - 0.03);
        uv.push(x + 950, y + 30);
        col.push(rgb(0.17, 0.115, 0.066));
    }
    plate(m, "daub", 2, 2, pos, uv, col, false, 0.02);
}

/** Adds everything in another model, moved by (dx, dy, dz). */
export function merge(m: Model, from: Model, dx: number, dy: number, dz: number): void {
    for (const [look, b] of from.batches) {
        const into = m.batch(look), at = into.pos.length / 3;
        for (let i = 0; i < b.pos.length; i += 3) into.pos.push(b.pos[i] + dx, b.pos[i + 1] + dy, b.pos[i + 2] + dz);
        for (const v of b.nor) into.nor.push(v);
        for (const v of b.uv) into.uv.push(v);
        for (const v of b.col) into.col.push(v);
        for (const k of b.idx) into.idx.push(k + at);
        for (const [k, v] of b.lift) into.lift.set(k + at, v);
    }
}

// ---- Finishing ---------------------------------------------------------------------------------------------------------

/**
 * Builds the meshes and bakes how open each vertex is to the sky into colour alpha, like Model.finish, but each vertex looks from just off its
 * surface, so faces that lie close together do not blacken each other.
 */
export function shaded(m: Model, name: string, o: { radius: number; samples?: number; ground?: boolean; blockers?: Mesh[] }): Group {
    const root = new Group();
    root.name = name;
    const meshes: Mesh[] = [], looks: Batch[] = [], eyes: Mesh[] = [];
    for (const [look, b] of m.batches) {
        if (b.idx.length === 0) continue;
        const g = new BufferGeometry();
        const place = new Float32Array(b.pos), nor = new Float32BufferAttribute(new Float32Array(b.nor), 3), index = new Uint32BufferAttribute(new Uint32Array(b.idx), 1);
        g.setAttribute("position", new Float32BufferAttribute(place, 3));
        g.setAttribute("normal", nor);
        g.setAttribute("uv", new Float32BufferAttribute(new Float32Array(b.uv), 2));
        g.setIndex(index);
        const mesh = new Mesh(g, new MeshStandardMaterial({ vertexColors: true }));
        mesh.name = look;
        root.add(mesh);
        meshes.push(mesh);
        looks.push(b);
        const off = new Float32Array(b.pos), base = look === "thatch" ? 0.03 : 0.004;
        for (let i = 0; i < b.pos.length / 3; i++) {
            const k = b.lift.get(i) ?? base;
            for (let q = 0; q < 3; q++) off[i * 3 + q] = b.pos[i * 3 + q] + b.nor[i * 3 + q] * k;
        }
        const h = new BufferGeometry();
        h.setAttribute("position", new Float32BufferAttribute(off, 3));
        h.setAttribute("normal", new Float32BufferAttribute(new Float32Array(b.nor), 3));
        h.setIndex(new Uint32BufferAttribute(new Uint32Array(b.idx), 1));
        eyes.push(new Mesh(h, new MeshStandardMaterial()));
    }
    const blockers = [...meshes, ...(o.blockers ?? [])];
    if (o.ground !== false) {
        const ground = new Mesh(new PlaneGeometry(60, 60), new MeshStandardMaterial());
        ground.rotation.x = -Math.PI / 2;
        blockers.push(ground);
    }
    const open = s.bakeVertexAO(eyes, { radius: o.radius, samples: o.samples ?? 48, blockers, smooth: 0 });
    for (let k = 0; k < meshes.length; k++) {
        const b = looks[k], n = b.col.length, bytes = new Uint8Array(n), straw = meshes[k].name === "thatch";
        for (let i = 0; i < n; i++) {
            const alpha = i % 4 === 3;
            let v = alpha ? open[k].getX(Math.floor(i / 4)) : Math.sqrt(Math.max(0, b.col[i]));
            // Loose straw would leave burn marks on the thatch under it; elsewhere a little light always finds its way in.
            if (alpha) v = straw ? 0.42 + 0.58 * v : 0.1 + 0.9 * v;
            bytes[i] = Math.round(clamp(v, 0, 1) * 255);
        }
        meshes[k].geometry.setAttribute("color", new Uint8BufferAttribute(bytes, 4, true));
    }
    return root;
}

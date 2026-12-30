// Trees and bushes at three levels of detail; beyond those a baked picture stands in (textures/faraway.png.ts).
// Growing follows ideas from EZ-Tree (MIT, third_party/vegetation/SOURCE.txt): limbs, side branches, then leaves on twigs. Here every limb
// aims for a point on the outline its species grows to, the leaves are photographed sprays (assets/textures/sprays.png), and each one
// learns from a shade grid how much sky it still sees, which darkens the inside of a crown and turns its light the right way.
import { BufferGeometry, Float32BufferAttribute, Group, Mesh, MeshStandardMaterial, Object3D, Uint32BufferAttribute, Uint8BufferAttribute, Vector3 } from "three";
import sprays from "../src/world/sprays.json";
import { clamp, lerp, noise2, Rng } from "../src/world/noise";

type Tint = { r: number; g: number; b: number };
const rgb = (r: number, g: number, b: number): Tint => ({ r, g, b });
const UP = new Vector3(0, 1, 0);
/** Texture coordinate of plain colour, for trunks and fruit drawn with the leaves. */
const PLAIN = 3;

// ---- Shape of a tree ------------------------------------------------------------------------------------------------

class Stem {
    pts: Vector3[] = [];
    rad: number[] = [];
    constructor(readonly level: number) {}
    spot(t: number): number { return Math.min(Math.floor(clamp(t, 0, 1) * (this.pts.length - 1)), this.pts.length - 2); }
    at(t: number, out: Vector3): Vector3 { const i = this.spot(t); return out.lerpVectors(this.pts[i], this.pts[i + 1], clamp(t, 0, 1) * (this.pts.length - 1) - i); }
    way(t: number, out: Vector3): Vector3 { const i = this.spot(t); return out.subVectors(this.pts[i + 1], this.pts[i]).normalize(); }
    thick(t: number): number { const i = this.spot(t); return lerp(this.rad[i], this.rad[i + 1], clamp(t, 0, 1) * (this.pts.length - 1) - i); }
    length(): number { let s = 0; for (let i = 1; i < this.pts.length; i++) s += this.pts[i].distanceTo(this.pts[i - 1]); return s; }
}
/** A spray of leaves: foot, direction, the side it shows, size, picture. */
type Spray = { p: Vector3; a: Vector3; n: Vector3; len: number; wide: number; cell: number[]; tint: Tint; droop: number; fold: number; kind: string };
class Tree {
    stems: Stem[] = [];
    sprays: Spray[] = [];
    fruit: Vector3[] = [];
    axis: Vector3[] = [];
}

/** How much sky each place in the crown still sees, from a grid of how many leaves stand where. */
class Shade {
    private readonly step = 0.5;
    private readonly nx: number; private readonly ny: number; private readonly nz: number;
    private readonly x0: number; private readonly z0: number;
    private readonly full: Float32Array;
    private readonly dirs: Vector3[] = [];
    constructor(half: number, tall: number) {
        this.nx = Math.ceil((half * 2) / this.step) + 2;
        this.nz = this.nx;
        this.ny = Math.ceil(tall / this.step) + 2;
        this.x0 = -half - this.step;
        this.z0 = this.x0;
        this.full = new Float32Array(this.nx * this.ny * this.nz);
        const n = 18;
        for (let i = 0; i < n; i++) {
            const y = 1 - 1.12 * ((i + 0.5) / n), a = i * 2.39996, q = Math.sqrt(1 - y * y);
            this.dirs.push(new Vector3(q * Math.cos(a), y, q * Math.sin(a)));
        }
    }
    private cell(x: number, y: number, z: number): number {
        const i = Math.floor((x - this.x0) / this.step), j = Math.floor(y / this.step), k = Math.floor((z - this.z0) / this.step);
        return i < 0 || j < 0 || k < 0 || i >= this.nx || j >= this.ny || k >= this.nz ? -1 : (j * this.nz + k) * this.nx + i;
    }
    add(p: Vector3, area: number): void {
        const c = this.cell(p.x, p.y, p.z);
        if (c >= 0) this.full[c] += area / (this.step * this.step * this.step);
    }
    count(p: Vector3): number { const c = this.cell(p.x, p.y, p.z); return c < 0 ? 0 : this.full[c]; }
    /** 0 shut in .. 1 open sky; `open` is left pointing to where most light comes from. */
    look(p: Vector3, open: Vector3): number {
        const at = [0.45, 0.95, 1.5, 2.2, 3.1, 4.3, 5.8], w = [0.5, 0.5, 0.6, 0.8, 1.0, 1.35, 1.5];
        let sum = 0, tot = 0;
        open.set(0, 0, 0);
        for (const d of this.dirs) {
            let s = 0;
            for (let k = 0; k < at.length; k++) {
                const c = this.cell(p.x + d.x * at[k], p.y + d.y * at[k], p.z + d.z * at[k]);
                if (c >= 0) s += this.full[c] * w[k];
            }
            const t = Math.exp(-0.42 * s), k = 0.35 + Math.max(0, d.y);
            sum += t * k;
            tot += k;
            open.addScaledVector(d, t * k);
        }
        open.normalize();
        return sum / tot;
    }
}

type Habit = {
    seed: number; tall: number; spread: number; clear: number; girth: number;
    /** Where the crown is widest (0 foot .. 1 top), and how blunt it is below and above. */
    peak: number; below: number; above: number;
    limbs: number;
    /** How far up the crown the trunk runs before it is lost among the limbs. */
    leader: number;
    /** Angle of the lowest and highest limbs from upright, in degrees, and the way their tips point (up is positive). */
    rise: number[]; lift: number; gnarl: number;
    /** Side branches per metre of limb and their length against it. */
    twigs: number; twigLen: number;
    cell: string; size: number;
    /** Leaf area allowed in one cubic metre. */
    dense: number;
    /** 0 leaves every way, 1 laid flat to the sky. */
    flat: number;
    /** Sprays hang by this much. */
    hang: number;
    tint: Tint; stubs?: number; ivy?: number; stems?: number;
};

function outline(h: Habit, v: number): number {
    if (v <= 0 || v >= 1) return 0;
    return v < h.peak ? Math.pow(Math.sin(((0.16 + 0.84 * (v / h.peak)) * Math.PI) / 2), h.below) : Math.pow(Math.cos((((v - h.peak) / (1 - h.peak)) * Math.PI) / 2), h.above);
}
const cellsOf = (id: string): number[][] => {
    const all: Record<string, number[][]> = {
        oak: sprays.oak, beech: sprays.beech, lime: sprays.lime, ash: sprays.ash, birch: sprays.birch, alder: sprays.alder, apple: sprays.apple, haw: sprays.haw, ivy: sprays.ivy, pine: sprays.pine, bare: sprays.bare,
        willow: sprays.willow, spruce: sprays.spruce,
    };
    return all[id];
};

const t1 = new Vector3(), t2 = new Vector3(), t3 = new Vector3(), side = new Vector3(), way = new Vector3(), away = new Vector3();
function randomWay(r: Rng, out: Vector3): Vector3 { return out.set(r.spread(1), r.spread(1), r.spread(1)).normalize(); }

function curve(level: number, from: Vector3, d0: Vector3, to: Vector3, d1: Vector3, r0: number, r1: number, gnarl: number, step: number, seed: number): Stem {
    const s = new Stem(level), len = from.distanceTo(to), n = Math.max(3, Math.round(len / step));
    const a = t1.copy(from).addScaledVector(d0, len * 0.38).clone(), b = t2.copy(to).addScaledVector(d1, -len * 0.34).clone();
    for (let i = 0; i <= n; i++) {
        const t = i / n, q = 1 - t, p = new Vector3();
        p.addScaledVector(from, q * q * q).addScaledVector(a, 3 * q * q * t).addScaledVector(b, 3 * q * t * t).addScaledVector(to, t * t * t);
        const g = gnarl * len * Math.min(1, t * 3) * (1 - 0.4 * t), f = 2.6 + len * 0.25;
        p.x += g * noise2(t * f + seed, 1.7);
        p.y += g * 0.7 * noise2(t * f + seed, 6.1);
        p.z += g * noise2(t * f + seed, 11.3);
        s.pts.push(p);
        s.rad.push(Math.max(r1, r0 * Math.pow(1 - t, 0.72) + r1 * t));
    }
    return s;
}

/** Puts one spray on a twig, facing outwards and to the sky, unless the place is full or outside the crown. */
function leafOut(tree: Tree, h: Habit, shade: Shade, r: Rng, p: Vector3, dir: Vector3, mid: Vector3, limbTint: Tint, scale = 1): void {
    const size = h.size * scale * r.range(0.74, 1.18);
    away.subVectors(p, mid).normalize();
    way.copy(dir);
    way.y -= h.hang;
    way.addScaledVector(randomWay(r, t3), 0.28).normalize();
    t2.copy(p).addScaledVector(way, size * 0.5);
    if (shade.count(t2) > h.dense) return;
    const n = new Vector3().addScaledVector(UP, 0.45 + h.flat).addScaledVector(away, 0.75).addScaledVector(randomWay(r, t3), 0.8 - 0.4 * h.flat);
    n.addScaledVector(way, -n.dot(way)).normalize();
    const cells = cellsOf(h.cell), sun = clamp(0.5 + 0.5 * away.y, 0, 1), v = r.range(0.86, 1.14) * (0.9 + 0.16 * sun), w = r.spread(0.05) + 0.05 * (sun - 0.5);
    tree.sprays.push({
        p: p.clone(), a: way.clone(), n, len: size, wide: size * (r.chance(0.5) ? 1 : -1), cell: cells[r.int(cells.length)], droop: r.range(0.1, 0.3) + h.hang * 0.1, fold: -r.range(0.12, 0.5), kind: h.cell,
        tint: rgb(limbTint.r * v * (1 + w), limbTint.g * v, limbTint.b * v * (1 - w)),
    });
    for (const k of [0.3, 0.6, 0.9]) shade.add(t3.copy(p).addScaledVector(way, size * k), (size * size * 0.45) / 3);
}

function broad(h: Habit): Tree {
    const r = new Rng(h.seed), tree = new Tree(), crown = h.tall - h.clear;
    const shade = new Shade(h.spread * 1.35 + 1, h.tall * 1.1 + 1);
    const top = h.clear + crown * h.leader;
    const trunk = new Stem(0), leanX = r.spread(0.05), leanZ = r.spread(0.05), many = Math.max(6, Math.round(top / 0.4));
    for (let i = 0; i <= many; i++) {
        const y = -0.4 + ((top + 0.4) * i) / many, q = Math.max(0, y);
        trunk.pts.push(new Vector3(leanX * q + h.gnarl * 2.2 * noise2(q * 0.42 + h.seed, 2.2) * Math.min(1, q / 2), y, leanZ * q + h.gnarl * 2.2 * noise2(q * 0.42 + h.seed, 7.4) * Math.min(1, q / 2)));
        trunk.rad.push(Math.max(0.02, h.girth * 0.5 * Math.pow(clamp(1 - q / (top * (h.leader < 0.6 ? 1.9 : 1.03)), 0, 1), 0.72)));
    }
    tree.stems.push(trunk);
    const mid = trunk.at(1, new Vector3()).multiplyScalar(0.6);
    mid.y = h.clear + crown * Math.min(0.42, h.peak);
    tree.axis.push(mid.clone());
    const axis = (y: number, out: Vector3): Vector3 => trunk.at((y + 0.4) / (top + 0.4), out);
    for (let i = 0; i < h.limbs; i++) {
        const v = 0.05 + 0.93 * Math.pow((i + 0.5) / h.limbs, 0.92), a = i * 2.39996 + r.spread(0.42);
        const reach = h.spread * outline(h, v) * r.range(0.72, 1.12) + 0.15;
        const out = new Vector3(Math.cos(a), 0, Math.sin(a));
        const y = h.clear + crown * v + r.spread(crown * 0.03);
        const tip = axis(Math.min(y, top), new Vector3()).addScaledVector(out, reach);
        tip.y = y;
        const up = (lerp(h.rise[0], h.rise[1], v) * Math.PI) / 180;
        const foot = clamp(y - (reach / Math.tan(up)) * 0.8, h.clear * r.range(0.82, 1), top * 0.97);
        const from = axis(foot, new Vector3());
        const d0 = new Vector3().copy(out).multiplyScalar(Math.sin(up)).addScaledVector(UP, Math.cos(up)), d1 = new Vector3().copy(out).addScaledVector(UP, h.lift + r.spread(0.15)).normalize();
        const len = from.distanceTo(tip), base = trunk.thick((foot + 0.4) / (top + 0.4));
        const limb = curve(1, from, d0, tip, d1, Math.min(base * 0.78, h.girth * (h.leader < 0.6 ? 0.3 : 0.2) * (0.45 + 0.6 * (len / (h.spread + 1)))), 0.012, h.gnarl, clamp(h.spread * 0.085, 0.2, 0.42), h.seed * 3.1 + i);
        tree.stems.push(limb);
        const lum = r.range(0.92, 1.08), hue = r.spread(0.05), tint = rgb(h.tint.r * lum * (1 + hue), h.tint.g * lum, h.tint.b * lum);
        const real = limb.length(), m = Math.max(2, Math.round(real * h.twigs));
        for (let j = 0; j < m; j++) {
            const u = lerp(0.2, 0.96, (j + r.range(0.15, 0.85)) / m), p = limb.at(u, new Vector3());
            limb.way(u, way);
            side.crossVectors(way, UP).normalize();
            const sgn = j % 2 === 0 ? 1 : -1, ang = r.range(0.65, 1.15), roll = r.spread(0.75) + 0.12;
            const d = new Vector3().addScaledVector(way, Math.cos(ang)).addScaledVector(side, sgn * Math.sin(ang) * Math.cos(roll)).addScaledVector(UP, Math.sin(ang) * Math.sin(roll)).normalize();
            const l = (real * h.twigLen * (1.08 - 0.62 * u) + h.size * 0.4) * r.range(0.6, 1.15);
            const end = new Vector3().copy(p).addScaledVector(d, l);
            end.y += l * (0.1 + h.lift * 0.25) - h.hang * l * 0.3;
            // Keep inside the outline, a little ragged.
            const hv = (end.y - h.clear) / crown, lim = h.spread * outline(h, clamp(hv, 0.02, 0.98)) * 1.08 + 0.25;
            axis(Math.min(end.y, top), t3);
            const q = Math.hypot(end.x - t3.x, end.z - t3.z);
            if (q > lim) { end.x = t3.x + ((end.x - t3.x) * lim) / q; end.z = t3.z + ((end.z - t3.z) * lim) / q; }
            const d2 = new Vector3().subVectors(end, p).normalize();
            const twig = curve(2, p, d, end, d2, Math.min(0.5 * limb.thick(u), 0.011 + 0.009 * l), 0.005, h.gnarl * 1.7 + 0.04, 0.34, h.seed + i * 7 + j);
            tree.stems.push(twig);
            const tl = twig.length(), k = Math.max(2, Math.round(tl / (h.size * 0.36)));
            for (let e = 0; e < k; e++) {
                const w = k === 1 ? 1 : lerp(0.18, 1, e / (k - 1)), at = twig.at(w, new Vector3());
                twig.way(w, way);
                side.crossVectors(way, UP).normalize();
                const s2 = e % 2 === 0 ? 1 : -1, open = w > 0.99 ? r.spread(0.3) : r.range(0.5, 1.0) * s2;
                const dir = new Vector3().addScaledVector(way, Math.cos(open)).addScaledVector(side, Math.sin(open)).addScaledVector(UP, 0.15 + r.spread(0.25)).normalize();
                // The dark middle of a crown carries few leaves.
                if (at.distanceTo(mid) < h.spread * 0.42 && r.chance(0.55)) continue;
                leafOut(tree, h, shade, r, at, dir, mid, tint);
                if (r.chance(0.6)) leafOut(tree, h, shade, r, at, randomWay(r, t2).multiplyScalar(0.7).add(dir).normalize().clone(), mid, tint, 0.9);
            }
        }
        limb.way(1, way);
        for (let e = 0; e < 3; e++) leafOut(tree, h, shade, r, limb.at(1 - e * 0.05, new Vector3()), new Vector3().copy(way).addScaledVector(randomWay(r, t2), 0.5).normalize(), mid, tint);
    }
    root0(tree, trunk, h.girth, r);
    // Dead wood: broken stubs low on the trunk and bare twigs in the shade.
    for (let i = 0; i < (h.stubs ?? 0); i++) {
        const y = h.clear * r.range(0.45, 1.0), a = r.next() * 6.28, long = r.chance(0.35), l = long ? r.range(0.7, 1.5) : r.range(0.1, 0.3), out = new Vector3(Math.cos(a), r.range(-0.1, 0.5), Math.sin(a)).normalize(), from = axis(y, new Vector3());
        const thick = h.girth * r.range(0.035, 0.06) + 0.012, to = new Vector3().copy(from).addScaledVector(out, l + trunk.thick((y + 0.4) / (top + 0.4)));
        if (long) to.y -= l * 0.25;
        const stub = curve(3, from, out, to, new Vector3(out.x, out.y - (long ? 0.5 : 0), out.z).normalize(), thick, long ? 0.008 : thick * 0.72, long ? 0.12 : 0.03, long ? 0.22 : 0.1, i * 3 + h.seed);
        // Close the broken end.
        stub.pts.push(new Vector3().copy(to).addScaledVector(out, 0.012));
        stub.rad.push(0.002);
        tree.stems.push(stub);
    }
    const bare = cellsOf("bare");
    for (let i = 0; i < Math.round(h.limbs * 0.9); i++) {
        const limb = tree.stems[1 + r.int(h.limbs)];
        if (limb.level !== 1) continue;
        const u = r.range(0.15, 0.55), p = limb.at(u, new Vector3());
        limb.way(u, way);
        const d = randomWay(r, new Vector3()).add(way).addScaledVector(UP, -0.35).normalize(), n = randomWay(r, new Vector3());
        n.addScaledVector(d, -n.dot(d)).normalize();
        tree.sprays.push({ p, a: d, n, len: h.size * r.range(0.8, 1.3), wide: h.size, cell: bare[r.int(bare.length)], tint: rgb(0.13, 0.115, 0.095), droop: 0.05, fold: 0, kind: "dead" });
    }
    if (h.ivy !== undefined) climb(tree, trunk, h.ivy, h.girth, r, top + 0.4);
    return tree;
}

/** Roots that leave the foot of a trunk and dive into the ground. */
function root0(tree: Tree, trunk: Stem, girth: number, r: Rng): void {
    const n = girth > 0.55 ? 7 : girth > 0.3 ? 5 : 3, foot = trunk.at(0.4 / (trunk.pts[trunk.pts.length - 1].y + 0.4), new Vector3());
    for (let i = 0; i < n; i++) {
        const a = ((i + r.spread(0.3)) / n) * 6.2832, out = new Vector3(Math.cos(a), 0, Math.sin(a)), l = girth * r.range(0.75, 1.6), thick = girth * r.range(0.13, 0.2);
        const from = new Vector3().copy(foot).addScaledVector(out, girth * 0.22), to = new Vector3().copy(foot).addScaledVector(out, girth * 0.45 + l);
        from.y = girth * r.range(0.3, 0.6);
        to.y = -0.16 - 0.1 * girth;
        tree.stems.push(curve(4, from, new Vector3(out.x * 0.55, -1, out.z * 0.55).normalize(), to, new Vector3(out.x, -0.16, out.z).normalize(), thick, thick * 0.35, 0.05, Math.max(0.1, girth * 0.2), i * 5 + girth * 40));
    }
}

/** Ivy up the weather side of a trunk. */
function climb(tree: Tree, trunk: Stem, high: number, girth: number, r: Rng, whole: number): void {
    const cells = cellsOf("ivy"), n = Math.round(high * 15);
    for (let i = 0; i < n; i++) {
        const y = high * Math.pow((i + 0.5) / n, 1.15), a = 3.7 + r.spread(1.9 - 1.1 * (y / high)), t = (y + 0.4) / whole;
        const c = trunk.at(t, new Vector3()), rad = trunk.thick(t) * (1 + 0.55 * Math.exp(-y / (girth * 0.75)));
        const n0 = new Vector3(Math.cos(a), 0.12, Math.sin(a)).normalize(), p = new Vector3().copy(c).addScaledVector(n0, rad + 0.03 + 0.07 * r.next());
        const len = r.range(0.5, 0.85) * (1.1 - 0.35 * (y / high)), v = r.range(0.8, 1.2);
        p.y -= len * 0.5;
        tree.sprays.push({ p, a: new Vector3(r.spread(0.25), 1, r.spread(0.25)).normalize(), n: n0, len, wide: len * (r.chance(0.5) ? 1 : -1), cell: cells[r.int(cells.length)], tint: rgb(0.036 * v, 0.058 * v, 0.022 * v), droop: 0, fold: -0.32 * (len / Math.max(rad, 0.2)) * 0.5, kind: "ivy" });
    }
}

/** Several stems from one root: hazel, thorn and the like. */
function shrub(h: Habit): Tree {
    const r = new Rng(h.seed), tree = new Tree(), shade = new Shade(h.spread * 1.5 + 0.6, h.tall * 1.2 + 0.6), mid = new Vector3(0, h.tall * 0.42, 0);
    tree.axis.push(mid.clone());
    const n = h.stems ?? 9;
    for (let i = 0; i < n; i++) {
        const a = i * 2.39996 + r.spread(0.4), q = Math.sqrt((i + 0.4) / n), out = new Vector3(Math.cos(a), 0, Math.sin(a)), from = new Vector3().copy(out).multiplyScalar(0.12 * q);
        from.y = -0.15;
        const tip = new Vector3().copy(out).multiplyScalar(h.spread * q * r.range(0.75, 1.1));
        tip.y = h.tall * (1.02 - 0.62 * q * q) * r.range(0.8, 1.08);
        const stem = curve(1, from, new Vector3().copy(out).multiplyScalar(0.5 * q + 0.1).add(UP).normalize(), tip, new Vector3().copy(out).multiplyScalar(0.8).addScaledVector(UP, 0.5 - q).normalize(), h.girth * 0.5 * r.range(0.6, 1.1), 0.006, 0.07, 0.3, h.seed + i);
        tree.stems.push(stem);
        const lum = r.range(0.9, 1.1), tint = rgb(h.tint.r * lum, h.tint.g * lum, h.tint.b * lum), m = Math.round(stem.length() * h.twigs);
        for (let j = 0; j < m; j++) {
            const u = lerp(0.16, 1, (j + 0.5) / m), p = stem.at(u, new Vector3());
            stem.way(u, way);
            const d = randomWay(r, new Vector3()).multiplyScalar(1.1).add(way).addScaledVector(out, 0.35);
            d.y = Math.abs(d.y) * 0.7;
            d.normalize();
            const l = h.size * r.range(0.3, 0.9), end = new Vector3().copy(p).addScaledVector(d, l), twig = curve(2, p, d, end, d, 0.008, 0.004, 0.05, 0.3, j + i * 5);
            tree.stems.push(twig);
            for (let e = 0; e < 3; e++) leafOut(tree, h, shade, r, twig.at(1 - e * 0.35, new Vector3()), new Vector3().copy(d).addScaledVector(randomWay(r, t2), 0.7).normalize(), mid, tint);
        }
    }
    return tree;
}

type Cone = { seed: number; tall: number; spread: number; girth: number; clear: number; tiers: number; arms: number; sag: number; size: number; tint: Tint; ragged: number };
/** Spruce and fir: tiers of boughs that hang low on the tree and reach up near its top. */
function cone(h: Cone): Tree {
    const r = new Rng(h.seed), tree = new Tree(), trunk = new Stem(0), n = Math.round(h.tall / 0.5), cells = cellsOf("spruce");
    for (let i = 0; i <= n; i++) {
        const y = -0.4 + ((h.tall * 0.97 + 0.4) * i) / n;
        trunk.pts.push(new Vector3(0.1 * noise2(y * 0.2 + h.seed, 1), y, 0.1 * noise2(y * 0.2 + h.seed, 5)));
        trunk.rad.push(Math.max(0.012, h.girth * 0.5 * Math.pow(clamp(1 - Math.max(0, y) / h.tall, 0, 1), 0.85)));
    }
    tree.stems.push(trunk);
    root0(tree, trunk, h.girth, r);
    tree.axis.push(new Vector3(0, h.tall * 0.45, 0));
    for (let i = 0; i < h.tiers; i++) {
        const v = (i + r.range(0.2, 0.8)) / h.tiers, y = h.clear + (h.tall * 0.975 - h.clear) * v, arms = Math.max(3, Math.round(h.arms * (1 - 0.4 * v)));
        for (let k = 0; k < arms; k++) {
            if (r.chance(h.ragged)) continue;
            const a = ((k + r.spread(0.32)) / arms) * 6.2832 + i * 1.1, out = new Vector3(Math.cos(a), 0, Math.sin(a));
            const len = (h.spread * Math.pow(1 - v, 0.92) * Math.min(1, 0.76 + v * 2.2) + 0.2) * r.range(0.72, 1.14);
            // Old boughs bow down and lift their ends; young ones reach for the light.
            const start = lerp(-0.12, 0.75, v), end = lerp(-h.sag, 0.55, Math.pow(v, 0.7)), from = trunk.at((y + 0.4) / (h.tall * 0.97 + 0.4), new Vector3());
            const tip = new Vector3().copy(from).addScaledVector(out, len);
            tip.y += len * ((start + end) * 0.5);
            const arm = curve(1, from, new Vector3().copy(out).addScaledVector(UP, start).normalize(), tip, new Vector3().copy(out).addScaledVector(UP, end + 0.35 * (1 - v)).normalize(), 0.012 + 0.012 * len, 0.006, 0.03, 0.45, i * 9 + k);
            tree.stems.push(arm);
            const lum = r.range(0.86, 1.14), m = Math.max(1, Math.round((len / h.size) * 2.3));
            for (let j = 0; j < m; j++) {
                const u = m === 1 ? 0.35 : lerp(0.12, 0.78, j / (m - 1)), p = arm.at(u, new Vector3());
                arm.way(u, way);
                side.crossVectors(way, UP).normalize();
                const s = j === m - 1 ? r.spread(0.12) : (j % 2 === 0 ? 1 : -1) * r.range(0.45, 0.8), size = h.size * r.range(0.8, 1.15) * (0.62 + 0.38 * Math.min(1, len / h.size)) * (j === m - 1 ? 1 : 0.86);
                const d = new Vector3().addScaledVector(way, Math.cos(s)).addScaledVector(side, Math.sin(s)).addScaledVector(UP, -0.12 * (1 - v)).normalize();
                const nn = new Vector3().copy(UP).addScaledVector(out, 0.3).addScaledVector(side, r.spread(0.9));
                nn.addScaledVector(d, -nn.dot(d)).normalize();
                const e = r.range(0.9, 1.1) * lum, young = 1 + 0.22 * u;
                tree.sprays.push({ p, a: d, n: nn, len: size, wide: size * 0.94 * (r.chance(0.5) ? 1 : -1), cell: cells[r.int(cells.length)], tint: rgb(h.tint.r * e * young, h.tint.g * e * young, h.tint.b * e), droop: 0.22 * (1 - v), fold: -r.range(0.24, 0.42), kind: "spruce" });
                // A curtain of twigs hangs below each old bough.
                if (v < 0.9 && r.chance(0.92)) {
                    const dd = new Vector3().copy(way).multiplyScalar(0.55).addScaledVector(UP, -0.8).addScaledVector(side, r.spread(0.3)).normalize(), nd = new Vector3().crossVectors(dd, side).cross(dd).addScaledVector(out, 0.5);
                    nd.addScaledVector(dd, -nd.dot(dd)).normalize();
                    tree.sprays.push({ p, a: dd, n: nd, len: size * r.range(0.55, 0.85), wide: size * 0.8, cell: cells[r.int(cells.length)], tint: rgb(h.tint.r * e * 0.88, h.tint.g * e * 0.88, h.tint.b * e * 0.92), droop: 0, fold: -0.1, kind: "spruce" });
                }
            }
        }
    }
    for (let e = 0; e < 4; e++) {
        const d = new Vector3(r.spread(0.12), 1, r.spread(0.12)).normalize(), nn = new Vector3(Math.cos(e * 0.8), 0, Math.sin(e * 0.8));
        nn.addScaledVector(d, -nn.dot(d)).normalize();
        tree.sprays.push({ p: new Vector3(0, h.tall * (0.9 - e * 0.012), 0), a: d, n: nn, len: h.tall * 0.1, wide: h.tall * 0.05, cell: cells[e], tint: h.tint, droop: 0, fold: 0, kind: "spruce" });
    }
    return tree;
}

/** A weeping willow: an oak-like frame under a cloak of strands that arch out from the boughs and hang. */
function willow(h: Habit): Tree {
    const tree = broad({ ...h, cell: "bare", twigs: 1.5, dense: 0 }), r = new Rng(h.seed + 5), cells = cellsOf("willow"), mid = tree.axis[0];
    tree.sprays = [];
    const limbs = tree.stems.filter((s) => s.level === 1 || s.level === 2), crown = h.tall - h.clear;
    const put = (p: Vector3, d: Vector3, n: Vector3, len: number, wide: number, cell: number[], t: Tint, droop: number): void => {
        n.addScaledVector(d, -n.dot(d)).normalize();
        tree.sprays.push({ p, a: d, n, len, wide: wide * (r.chance(0.5) ? 1 : -1), cell, tint: t, droop, fold: -0.14, kind: "willow" });
    };
    for (let i = 0; i < 900; i++) {
        const s = limbs[r.int(limbs.length)], u = r.range(s.level === 1 ? 0.4 : 0.15, 1), p = s.at(u, new Vector3());
        away.set(p.x - mid.x, 0, p.z - mid.z);
        const q = away.length();
        away.normalize();
        const a = Math.atan2(away.z, away.x) + r.spread(q < 1.6 ? 3.1 : 0.9), out = new Vector3(Math.cos(a), 0, Math.sin(a)), lum = r.range(0.78, 1.2), hue = r.spread(0.08), high = clamp((p.y - h.clear) / crown, 0, 1);
        const t = rgb(h.tint.r * lum * (1 + hue), h.tint.g * lum, h.tint.b * lum * (1 - hue));
        // The first length springs outwards and bends over.
        const l0 = r.range(1.1, 1.9), d0 = new Vector3().copy(out).multiplyScalar(r.range(0.55, 1)).addScaledVector(UP, r.range(0.1, 0.75) * (0.4 + 0.6 * high)).normalize(), bow = r.range(0.75, 1.15), c0 = cells[r.int(cells.length)];
        const hangs = r.chance(q > h.spread * 0.45 ? 0.75 : 0.25);
        put(p, d0, new Vector3().copy(UP).addScaledVector(out, 0.9).addScaledVector(randomWay(r, t3), 0.5), l0, 0.6 * r.range(0.8, 1.2), [c0[0], c0[1], c0[2], hangs ? lerp(c0[1], c0[3], 0.75) : c0[3]], t, bow);
        if (!hangs) continue;
        const from = new Vector3().copy(p).addScaledVector(d0, l0 * 0.97);
        from.y -= bow * l0 * 0.94;
        const low = Math.max(0.3, r.range(0.35, 2.4) + (r.chance(0.25) ? 1.2 : 0)), len = from.y - low, pieces = Math.round(len / 1.9);
        for (let k = 0; k < pieces; k++) {
            const one = len / pieces, c = cells[r.int(cells.length)], last = k === pieces - 1, v = 0.95 + 0.1 * (k / Math.max(1, pieces)), dd = new Vector3(out.x * 0.1 * (1 - k / pieces), -1, out.z * 0.1 * (1 - k / pieces)).normalize(), turn = a + r.spread(0.9);
            put(new Vector3().copy(from), dd, new Vector3(Math.cos(turn), 0.3, Math.sin(turn)), one * (last ? 1.12 : 1.05), 0.5 * r.range(0.8, 1.15), [c[0], c[1], c[2], last ? c[3] : lerp(c[1], c[3], 0.72)], rgb(t.r * v, t.g * v, t.b * v), 0);
            from.addScaledVector(dd, one);
        }
    }
    return tree;
}

// ---- Turning shapes into meshes -------------------------------------------------------------------------------------

class Skin {
    pos: number[] = []; nor: number[] = []; uv: number[] = []; col: number[] = []; idx: number[] = [];
    put(p: Vector3, n: Vector3, u: number, v: number, t: Tint, ao: number): number {
        this.pos.push(p.x, p.y, p.z);
        this.nor.push(n.x, n.y, n.z);
        this.uv.push(u, v);
        this.col.push(t.r, t.g, t.b, ao);
        return this.pos.length / 3 - 1;
    }
    /** Colours are linear and stored as roots, as every surface shader here expects. */
    mesh(name: string): Mesh {
        const g = new BufferGeometry(), bytes = new Uint8Array(this.col.length);
        for (let i = 0; i < this.col.length; i++) bytes[i] = Math.round(clamp(i % 4 === 3 ? this.col[i] : Math.sqrt(Math.max(0, this.col[i])), 0, 1) * 255);
        g.setAttribute("position", new Float32BufferAttribute(new Float32Array(this.pos), 3));
        g.setAttribute("normal", new Float32BufferAttribute(new Float32Array(this.nor), 3));
        g.setAttribute("uv", new Float32BufferAttribute(new Float32Array(this.uv), 2));
        g.setAttribute("color", new Uint8BufferAttribute(bytes, 4, true));
        g.setIndex(new Uint32BufferAttribute(new Uint32Array(this.idx), 1));
        const m = new Mesh(g, new MeshStandardMaterial({ vertexColors: true }));
        m.name = name;
        return m;
    }
}

const open = new Vector3(), pt = new Vector3(), nn = new Vector3(), sd = new Vector3(), dn = new Vector3();
/** One spray as a bent card. Its light comes partly from the way it faces and partly from the open side of the crown. */
function card(k: Skin, s: Spray, shade: Shade, mid: Vector3, along: number, across: number, soft: number): void {
    sd.crossVectors(s.a, s.n).normalize();
    const c = s.cell, first = k.pos.length / 3, w = Math.abs(s.wide), flip = s.wide < 0;
    for (let j = 0; j <= along; j++) {
        const t = j / along;
        pt.copy(s.p).addScaledVector(s.a, s.len * t);
        pt.y -= s.droop * s.len * t * t;
        // The foot of a spray lies under the leaves of its neighbours.
        const ao = shade.look(pt, open) * (s.kind === "ivy" || s.kind === "willow" ? 1 : lerp(0.5, 1.08, Math.sqrt(t)));
        away.subVectors(pt, mid).normalize();
        for (let i = 0; i <= across; i++) {
            const u = i / across - 0.5;
            t1.copy(pt).addScaledVector(sd, u * w).addScaledVector(s.n, Math.abs(u) * 2 * s.fold * w * 0.5);
            // The fold turns each half its own way.
            dn.copy(s.n).addScaledVector(sd, -Math.sign(u) * s.fold * 0.8);
            nn.copy(dn).multiplyScalar(1 - soft).addScaledVector(open, soft * 0.85).addScaledVector(away, soft * 0.45).normalize();
            k.put(t1, nn, flip ? lerp(c[2], c[0], i / across) : lerp(c[0], c[2], i / across), lerp(c[1], c[3], t), s.tint, clamp(ao * 1.12, 0.05, 1));
        }
    }
    for (let j = 0; j < along; j++) for (let i = 0; i < across; i++) {
        const a = first + j * (across + 1) + i, b = a + 1, d = a + across + 1, e = d + 1;
        k.idx.push(a, b, e, a, e, d);
    }
}

const fa = new Vector3(), fb = new Vector3(), fd = new Vector3();
/** Sweeps a round, slightly lumpy tube along a stem. The trunk's foot spreads into roots. */
function tube(k: Skin, s: Stem, sides: number, every: number, tint: Tint, shade: Shade, plain: boolean, roots: number, seed: number, tile = 1.1): void {
    const n = s.pts.length, rows: number[] = [];
    for (let i = 0; i < n; i += every) rows.push(i);
    if (rows[rows.length - 1] !== n - 1) rows.push(n - 1);
    const wraps = Math.max(1, Math.round((s.rad[Math.min(1, n - 1)] * 6.2832) / tile)), stretch = Math.max(0.12, (s.rad[Math.min(1, n - 1)] * 6.2832) / wraps);
    const pts: Vector3[] = [];
    let far0 = 0;
    fd.subVectors(s.pts[Math.min(n - 1, 1)], s.pts[0]).normalize();
    fa.set(Math.abs(fd.y) > 0.9 ? 1 : 0, Math.abs(fd.y) > 0.9 ? 0 : 1, 0.13);
    const first = k.pos.length / 3, along: number[] = [];
    for (let j = 0; j < rows.length; j++) {
        const i = rows[j], p = s.pts[i];
        if (j > 0) far0 += p.distanceTo(s.pts[rows[j - 1]]);
        along.push(far0);
        fd.subVectors(s.pts[Math.min(n - 1, i + 1)], s.pts[Math.max(0, i - 1)]).normalize();
        fa.addScaledVector(fd, -fa.dot(fd)).normalize();
        fb.crossVectors(fd, fa);
        for (let q = 0; q <= sides; q++) {
            const a = ((q % sides) / sides) * 6.2832;
            let rr = s.rad[i];
            if (roots > 0) {
                const y = Math.max(-0.4, p.y), spread = Math.exp(-Math.max(0, y) / (roots * 0.45)), lobe = Math.pow(0.5 + 0.5 * Math.cos(a * 6 + seed + 1.1 * Math.sin(a * 2 + seed)), 1.3);
                rr *= 1 + spread * (0.24 + 0.3 * lobe) + 0.07 * noise2(a * 1.6 + seed, y * 0.9) + 0.05 * noise2(Math.cos(a) * 3 + seed, y * 2.3 + Math.sin(a) * 3);
            } else if (s.level === 1 || s.level === 4) rr *= 1 + 0.08 * noise2(a * 1.3 + seed, far0 * 1.7);
            pts.push(new Vector3().copy(p).addScaledVector(fa, Math.cos(a) * rr).addScaledVector(fb, Math.sin(a) * rr));
        }
    }
    const row = sides + 1;
    for (let j = 0; j < rows.length; j++) {
        const ao = shade.look(s.pts[rows[j]], open), ground = clamp(0.45 + Math.max(0, s.pts[rows[j]].y) * 0.7, 0, 1);
        for (let q = 0; q <= sides; q++) {
            const l = pts[j * row + ((q + sides - 1) % sides)], m = pts[j * row + ((q + 1) % sides)], a = pts[Math.max(0, j - 1) * row + q], b = pts[Math.min(rows.length - 1, j + 1) * row + q], p = pts[j * row + q];
            nn.crossVectors(t1.subVectors(m, l), t2.subVectors(b, a)).normalize();
            if (nn.dot(t3.subVectors(p, s.pts[rows[j]])) < 0) nn.multiplyScalar(-1);
            const v = 0.88 + 0.2 * noise2(p.x * 2.1 + seed, p.y * 1.4 + p.z);
            t3.copy(nn);
            if (plain) t3.addScaledVector(UP, 0.2).normalize();
            k.put(p, t3, plain ? PLAIN : (q / sides) * wraps, plain ? PLAIN : along[j] / stretch, rgb(tint.r * v, tint.g * v, tint.b * v), clamp((0.3 + 0.75 * ao) * ground, 0.06, 1));
        }
    }
    for (let j = 0; j < rows.length - 1; j++) for (let q = 0; q < sides; q++) {
        const a = first + j * row + q, b = a + 1, d = a + row, e = d + 1;
        k.idx.push(a, d, b, b, d, e);
    }
}
/** Fruit as small beads. */
function ball(k: Skin, at: Vector3, d: number, t: Tint, ao: number): void {
    const first = k.pos.length / 3;
    for (let j = 0; j <= 3; j++) for (let i = 0; i <= 5; i++) {
        const a = (i / 5) * 6.2832, b = (j / 3) * Math.PI;
        nn.set(Math.sin(b) * Math.cos(a), Math.cos(b), Math.sin(b) * Math.sin(a));
        k.put(t1.copy(at).addScaledVector(nn, d * 0.5), nn, PLAIN, PLAIN, t, ao);
    }
    for (let j = 0; j < 3; j++) for (let i = 0; i < 5; i++) { const a = first + j * 6 + i; k.idx.push(a, a + 1, a + 7, a, a + 7, a + 6); }
}

const root = new Group();
type Finish = { bark: Tint; half: number; tall: number; share: number; tile?: number; fruit?: Tint };
function emit(id: string, tree: Tree, f: Finish): void {
    const shade = new Shade(f.half, f.tall), r = new Rng(id.length * 77 + 5), mid = tree.axis[0];
    for (const s of tree.sprays) if (s.kind !== "dead" && s.kind !== "ivy" && s.kind !== "bare") for (const k of [0.2, 0.5, 0.8]) shade.add(t3.copy(s.p).addScaledVector(s.a, s.len * k), (s.len * Math.abs(s.wide) * (s.kind === "willow" ? 0.3 : 0.45)) / 3);
    const counts: string[] = [], hanging = tree.sprays[tree.sprays.length - 1].kind === "willow";
    // Simpler levels keep some of the same sprays, larger.
    const some = (share: number, grow: number): Spray[] => tree.sprays.filter((s, i) => s.kind !== "dead" && (s.kind === "ivy" || (i * 0.618034) % 1 < share)).map((s): Spray => (s.kind === "ivy" ? s : { ...s, p: new Vector3().copy(s.p).addScaledVector(s.a, hanging ? 0 : -s.len * (grow - 1) * 0.5), len: hanging ? s.len : s.len * grow, wide: s.wide * grow }));
    for (let lod = 0; lod < 3; lod++) {
        const leaves = new Skin(), wood = lod < 2 ? new Skin() : leaves;
        const list = lod === 0 ? tree.sprays : lod === 1 ? some(0.58, hanging ? 1.35 : 1.24) : some(f.share, hanging ? 2.5 : 2.05);
        for (const s of list) {
            const w = s.kind === "ivy" ? 0.25 : s.kind === "bare" || s.kind === "dead" ? 0.4 : s.kind === "spruce" ? 0.5 : 0.74, arch = s.kind === "willow" && s.droop > 0;
            card(leaves, s, shade, mid, arch ? 4 - lod : lod === 2 ? 1 : 2, s.kind === "ivy" ? 2 : lod === 0 && s.kind !== "willow" ? 2 : 1, w);
        }
        for (let i = 0; i < tree.stems.length; i++) {
            const s = tree.stems[i], big = s.rad[0];
            if (lod === 0) tube(wood, s, s.level === 0 ? (big > 0.25 ? 18 : 10) : s.level === 1 ? (big > 0.09 ? 8 : 5) : s.level === 4 ? 7 : s.level === 3 ? 5 : 3, s.level === 2 ? 2 : 1, f.bark, shade, false, s.level === 0 ? big * 2 : 0, i * 1.7, f.tile);
            else if (lod === 1 && (s.level < 2 || s.level === 4)) tube(wood, s, s.level === 0 ? 8 : big > 0.09 ? 5 : 3, s.level === 0 ? 2 : s.level === 4 ? 3 : 4, f.bark, shade, false, s.level === 0 ? big * 2 : 0, i * 1.7, f.tile);
            else if (lod === 2 && (s.level === 0 || (s.level === 1 && big > 0.1))) tube(wood, s, s.level === 0 ? 5 : 3, 5, rgb(f.bark.r * 0.5, f.bark.g * 0.5, f.bark.b * 0.5), shade, true, s.level === 0 ? big * 1.2 : 0, i * 1.7);
        }
        if (f.fruit !== undefined && lod < 2) for (const p of tree.fruit) ball(leaves, p, 0.082 * r.range(0.85, 1.12), r.chance(0.25) ? rgb(0.3, 0.26, 0.05) : rgb(f.fruit.r * r.range(0.7, 1.15), f.fruit.g * r.range(0.6, 1.6), f.fruit.b), clamp(0.25 + shade.look(p, open), 0, 1));
        root.add(leaves.mesh(`${id}_${lod}_leaves`));
        if (lod < 2) root.add(wood.mesh(`${id}_${lod}_bark`));
        let x = 0, y = 0;
        for (let i = 0; i < leaves.pos.length; i += 3) { x = Math.max(x, Math.hypot(leaves.pos[i], leaves.pos[i + 2])); y = Math.max(y, leaves.pos[i + 1]); }
        counts.push(`${list.length} sprays, ${Math.round(leaves.idx.length / 3)}${lod < 2 ? "+" + Math.round(wood.idx.length / 3) : ""} triangles` + (lod === 0 ? ` (${x.toFixed(1)} m wide, ${y.toFixed(1)} m tall)` : ""));
    }
    console.log(id + ": " + counts.join(" | "));
}

export default function bake(): Object3D {
    const oakBark = rgb(0.2, 0.178, 0.145), grey = rgb(0.25, 0.238, 0.205), dark = rgb(0.145, 0.125, 0.102), red = rgb(0.21, 0.145, 0.102), white = rgb(0.58, 0.56, 0.51);
    const oak: Habit = { seed: 3, tall: 13.2, spread: 6.5, clear: 2.5, girth: 1.0, peak: 0.44, below: 0.5, above: 0.42, limbs: 22, leader: 0.36, rise: [84, 24], lift: 0.2, gnarl: 0.075, twigs: 1.9, twigLen: 0.44, cell: "oak", size: 0.98, dense: 2.9, flat: 0.1, hang: 0, tint: rgb(0.078, 0.112, 0.026), stubs: 5 };
    emit("oak", broad(oak), { bark: oakBark, half: 9.5, tall: 16, share: 0.19 });
    emit("oak2", broad({ ...oak, seed: 12, tall: 15.4, spread: 5.7, clear: 3.8, girth: 0.86, peak: 0.5, limbs: 22, leader: 0.5, gnarl: 0.06, ivy: 6.5, tint: rgb(0.074, 0.11, 0.028) }), { bark: oakBark, half: 9, tall: 18, share: 0.19 });
    emit("ash", broad({ ...oak, seed: 8, tall: 17.2, spread: 4.9, clear: 4.6, girth: 0.6, peak: 0.52, below: 0.7, above: 0.7, limbs: 21, leader: 0.72, rise: [58, 20], lift: 0.45, gnarl: 0.045, twigs: 1.45, twigLen: 0.4, cell: "ash", size: 1.18, dense: 2.0, tint: rgb(0.074, 0.118, 0.032), stubs: 3 }), { bark: grey, half: 8, tall: 20, share: 0.19 });
    emit("lime", broad({ ...oak, seed: 15, tall: 15.0, spread: 4.7, clear: 2.3, girth: 0.78, peak: 0.34, below: 0.42, above: 0.72, limbs: 32, leader: 0.86, rise: [84, 24], lift: -0.15, gnarl: 0.04, twigs: 2.0, twigLen: 0.4, cell: "lime", size: 0.96, dense: 3.3, flat: 0.45, hang: 0.18, tint: rgb(0.083, 0.122, 0.026), stubs: 2 }), { bark: grey, half: 8, tall: 18, share: 0.19 });
    emit("beech", broad({ ...oak, seed: 21, tall: 16.4, spread: 5.7, clear: 3.6, girth: 0.74, peak: 0.42, below: 0.45, above: 0.56, limbs: 27, leader: 0.74, rise: [78, 22], lift: 0.05, gnarl: 0.04, twigs: 1.7, twigLen: 0.44, cell: "beech", size: 0.98, dense: 3.0, flat: 0.7, hang: 0.05, tint: rgb(0.066, 0.112, 0.024), stubs: 3 }), { bark: grey, half: 9, tall: 19, share: 0.19 });
    emit("birch", broad({ ...oak, seed: 27, tall: 12.8, spread: 2.9, clear: 3.2, girth: 0.26, peak: 0.46, below: 0.55, above: 0.62, limbs: 24, leader: 0.93, rise: [46, 18], lift: -0.15, gnarl: 0.065, twigs: 1.9, twigLen: 0.42, cell: "birch", size: 0.8, dense: 1.5, hang: 0.5, tint: rgb(0.1, 0.136, 0.036), stubs: 3 }), { bark: white, half: 5, tall: 15, share: 0.19 });
    emit("alder", broad({ ...oak, seed: 33, tall: 11.4, spread: 2.9, clear: 1.5, girth: 0.34, peak: 0.34, below: 0.42, above: 0.66, limbs: 28, leader: 0.93, rise: [74, 32], lift: 0.12, gnarl: 0.06, twigs: 1.9, twigLen: 0.44, cell: "alder", size: 0.84, dense: 2.9, tint: rgb(0.05, 0.084, 0.022), stubs: 3 }), { bark: dark, half: 5.5, tall: 14, share: 0.19 });
    const fruit = broad({ ...oak, seed: 41, tall: 4.9, spread: 2.7, clear: 1.35, girth: 0.3, peak: 0.5, below: 0.45, above: 0.5, limbs: 17, leader: 0.3, rise: [78, 28], lift: -0.05, gnarl: 0.1, twigs: 3.3, twigLen: 0.42, cell: "apple", size: 0.52, dense: 5.2, tint: rgb(0.074, 0.108, 0.034), stubs: 2 });
    const pick = new Rng(43);
    for (let i = 0; i < 46; i++) {
        const s = fruit.sprays[pick.int(fruit.sprays.length)];
        if (s.kind !== "apple" || s.p.y > 4.2) continue;
        const n = 1 + pick.int(3);
        for (let k = 0; k < n; k++) fruit.fruit.push(new Vector3().copy(s.p).addScaledVector(s.a, s.len * pick.range(0.3, 0.8)).add(new Vector3(pick.spread(0.09), -0.07 - pick.next() * 0.08, pick.spread(0.09))));
    }
    emit("apple", fruit, { bark: dark, half: 4.5, tall: 7, share: 0.19, fruit: rgb(0.42, 0.045, 0.03) });
    emit("haw", broad({ ...oak, seed: 47, tall: 4.7, spread: 2.2, clear: 0.75, girth: 0.2, peak: 0.42, below: 0.4, above: 0.55, limbs: 20, leader: 0.45, rise: [82, 24], lift: 0.05, gnarl: 0.1, twigs: 3.8, twigLen: 0.42, cell: "haw", size: 0.48, dense: 6.0, tint: rgb(0.06, 0.092, 0.023), stubs: 0 }), { bark: dark, half: 4, tall: 6.5, share: 0.19 });
    emit("hazel", shrub({ ...oak, seed: 53, tall: 2.7, spread: 1.7, girth: 0.07, twigs: 7.5, cell: "alder", size: 0.54, dense: 4.2, flat: 0.3, tint: rgb(0.066, 0.1, 0.024), stems: 13 }), { bark: dark, half: 3.4, tall: 4, share: 0.19 });
    emit("willow", willow({ ...oak, seed: 51, tall: 9.4, spread: 3.9, clear: 2.2, girth: 0.92, peak: 0.55, below: 0.6, above: 0.5, limbs: 17, leader: 0.35, rise: [62, 20], lift: -0.2, gnarl: 0.07, twigLen: 0.42, size: 0.9, tint: rgb(0.098, 0.12, 0.036), stubs: 1 }), { bark: oakBark, half: 7.5, tall: 11, share: 0.19 });
    emit("spruce", cone({ seed: 61, tall: 18.5, spread: 3.2, girth: 0.52, clear: 1.2, tiers: 38, arms: 7, sag: 0.62, size: 1.2, tint: rgb(0.04, 0.064, 0.027), ragged: 0.05 }), { bark: red, half: 5.5, tall: 21, share: 0.19 });
    emit("spruce2", cone({ seed: 67, tall: 15.5, spread: 2.5, girth: 0.4, clear: 2.2, tiers: 33, arms: 6, sag: 0.75, size: 1.1, tint: rgb(0.044, 0.066, 0.029), ragged: 0.13 }), { bark: red, half: 5, tall: 18, share: 0.19 });
    emit("fir", cone({ seed: 73, tall: 13.0, spread: 2.9, girth: 0.42, clear: 0.7, tiers: 30, arms: 7, sag: 0.2, size: 1.15, tint: rgb(0.042, 0.074, 0.034), ragged: 0.03 }), { bark: dark, half: 5, tall: 15, share: 0.19 });
    emit("pine", broad({ ...oak, seed: 79, tall: 16.2, spread: 4.0, clear: 7.4, girth: 0.46, peak: 0.55, below: 0.6, above: 0.42, limbs: 21, leader: 0.88, rise: [88, 42], lift: 0.25, gnarl: 0.1, twigs: 1.8, twigLen: 0.42, cell: "pine", size: 0.82, dense: 3.0, flat: 0.5, tint: rgb(0.06, 0.084, 0.037), stubs: 9 }), { bark: red, half: 6.5, tall: 19, share: 0.19 });
    emit("snag", broad({ ...oak, seed: 83, tall: 10.5, spread: 3.8, clear: 3.0, girth: 0.6, peak: 0.55, limbs: 13, leader: 0.72, rise: [66, 26], lift: 0.3, gnarl: 0.09, twigs: 0.9, twigLen: 0.4, cell: "bare", size: 1.2, dense: 0.9, tint: rgb(0.12, 0.108, 0.09), stubs: 6 }), { bark: rgb(0.19, 0.18, 0.16), half: 6.5, tall: 13, share: 0.19 });
    return root;
}

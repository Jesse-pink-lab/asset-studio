// Low plants and everything that lies about on the ground: meshes "p_NAME" hold one patch of each, "s_NAME" the spots where it stands
// (position is the foot, _spot turn and size). Weeds follow the walls and fences of the other models, so bake again after changing those.
import { BufferGeometry, Float32BufferAttribute, Group, Mesh, MeshBasicMaterial, MeshStandardMaterial, Object3D, Uint32BufferAttribute, Uint8BufferAttribute, Vector3 } from "three";
import sprays from "../src/world/sprays.json";
import { fieldKind, groundHeight, pathWear, riverDistance, riverHalf } from "../src/world/height";
import { forestDensity, tended } from "../src/world/landuse";
import { BRIDGE, fields, RACE, site, sites, SQUARE, stalls } from "../src/world/layout";
import { clamp, hash2, lerp, noise2, Rng, smooth } from "../src/world/noise";
import { trees } from "../src/world/planting";
import { kinds } from "../src/world/species";
import { cellOf, near, nearWall, solid } from "./lib/footprint";

type Tint = number[];
/** Pictures that keep their own colours are stored against this grey. */
const TRUE: Tint = [0.3, 0.3, 0.3], NETTLE: Tint = [0.064, 0.09, 0.027], FERN: Tint = [0.072, 0.108, 0.02], DOCK: Tint = [0.06, 0.086, 0.021];
const times = (t: Tint, k: number, warm = 0): Tint => [t[0] * k * (1 + warm), t[1] * k, t[2] * k * (1 - warm)];

class Patch {
    pos: number[] = []; nor: number[] = []; uv: number[] = []; col: number[] = []; rootAt: number[] = []; idx: number[] = [];
    vertex(p: Vector3, n: Vector3, u: number, v: number, t: Tint, ao: number, x: number, z: number, up: number): void {
        this.pos.push(p.x, p.y, p.z);
        this.nor.push(n.x, n.y, n.z);
        this.uv.push(u, v);
        this.col.push(t[0], t[1], t[2], ao);
        this.rootAt.push(x, z, up);
    }
    /** An upright picture. `way` is the direction its face looks, `lean` how far its top leans that way, `full` the height that counts as the top for the wind. */
    card(x: number, z: number, way: number, high: number, wide: number, cell: number[], t: Tint, cuts = 2, lean = 0, from = 0, full = high): void {
        const c = Math.cos(way), s = Math.sin(way), b = this.pos.length / 3, flip = hash2(x * 31, z * 17) < 0.5, n = new Vector3(s * 0.75, 0.5, c * 0.75).normalize();
        for (let j = 0; j <= cuts; j++) for (const e of [-0.5, 0.5]) {
            const k = j / cuts, l = lean * k * k;
            this.vertex(new Vector3(x + c * wide * e + s * l, from + high * k - Math.abs(l) * 0.3 * k, z - s * wide * e + c * l), n, lerp(cell[0], cell[2], flip ? 0.5 - e : e + 0.5), lerp(cell[1], cell[3], k), t, 1, x, z, (from + high * k) / full);
        }
        for (let j = 0; j < cuts; j++) { const a = b + j * 2; this.idx.push(a, a + 1, a + 3, a, a + 3, a + 2); }
    }
    /** Two pictures crossed. */
    plant(x: number, z: number, way: number, high: number, wide: number, cell: number[], t: Tint, r: Rng, cuts = 2): void {
        for (const e of [0, 1]) this.card(x, z, way + e * 1.571 + r.spread(0.25), high, wide, cell, t, cuts, r.spread(0.14) * high);
    }
    /** A thin stalk in plain colour. */
    stalk(x: number, z: number, way: number, high: number, wide: number, t: Tint, full: number): void {
        const c = Math.cos(way) * wide * 0.5, s = Math.sin(way) * wide * 0.5, b = this.pos.length / 3, n = new Vector3(Math.sin(way), 0.4, Math.cos(way)).normalize();
        for (const y of [0, high]) for (const e of [-1, 1]) this.vertex(new Vector3(x + c * e, y, z - s * e), n, -1, 0, t, 1, x, z, y / full);
        this.idx.push(b, b + 1, b + 3, b, b + 3, b + 2);
    }
    /** A leaf or picture that starts at a foot, rises and bows over. */
    frond(x: number, z: number, way: number, len: number, wide: number, cell: number[], t: Tint, rise: number, bow: number, cuts: number, full: number): void {
        const out = new Vector3(Math.sin(way), 0, Math.cos(way)), side = new Vector3(Math.cos(way), 0, -Math.sin(way)), b = this.pos.length / 3, p = new Vector3(x, 0.02, z);
        let a = rise;
        for (let j = 0; j <= cuts; j++) {
            const k = j / cuts, n = new Vector3().copy(out).multiplyScalar(-Math.sin(a)).add(new Vector3(0, Math.cos(a), 0)).normalize();
            for (const e of [-0.5, 0.5]) this.vertex(new Vector3().copy(p).addScaledVector(side, e * wide), n, lerp(cell[0], cell[2], e + 0.5), lerp(cell[1], cell[3], k), t, 0.65 + 0.35 * k, x, z, clamp(p.y / full, 0.08, 1));
            p.addScaledVector(out, (Math.cos(a) * len) / cuts);
            p.y += (Math.sin(a) * len) / cuts;
            a -= bow / cuts;
        }
        for (let j = 0; j < cuts; j++) { const q = b + j * 2; this.idx.push(q, q + 1, q + 3, q, q + 3, q + 2); }
    }
    /** A picture lying on the ground. */
    flat(x: number, z: number, way: number, wide: number, long: number, cell: number[], t: Tint, y: number, tilt = 0): void {
        const c = Math.cos(way), s = Math.sin(way), b = this.pos.length / 3, n = new Vector3(tilt * s, 1, tilt * c).normalize();
        for (const v of [0, 1]) for (const e of [-0.5, 0.5]) this.vertex(new Vector3(x + c * wide * e + s * long * (v - 0.5), y + tilt * long * v, z - s * wide * e + c * long * (v - 0.5)), n, lerp(cell[0], cell[2], e + 0.5), lerp(cell[1], cell[3], v), t, 1, x, z, 0.05);
        this.idx.push(b, b + 1, b + 3, b, b + 3, b + 2);
    }
    /** A broken stone, half sunk in the ground, with a face to every side. */
    stone(x: number, z: number, d: number, t: Tint, r: Rng): void {
        const k = r.next() * 50, sx = r.range(0.7, 1.3), sy = r.range(0.4, 0.75), sz = r.range(0.7, 1.3), p: Vector3[] = [], n = new Vector3(), e1 = new Vector3(), e2 = new Vector3();
        for (let j = 0; j <= 3; j++) for (let i = 0; i < 5; i++) {
            const a = (i / 5) * 6.2832 + (j % 2) * 0.6, q = 0.25 + (j / 3) * (Math.PI - 0.5);
            n.set(Math.sin(q) * Math.cos(a), Math.cos(q), Math.sin(q) * Math.sin(a));
            const w = 1 + 0.75 * noise2(n.x * 1.9 + k, n.z * 1.9 + n.y * 1.5 + k);
            p.push(new Vector3(x + n.x * d * 0.5 * w * sx, d * 0.1 + n.y * d * 0.5 * w * sy, z + n.z * d * 0.5 * w * sz));
        }
        const face = (a: Vector3, b: Vector3, c: Vector3): void => {
            n.crossVectors(e1.subVectors(b, a), e2.subVectors(c, a)).normalize();
            if (n.dot(e1.set((a.x + b.x + c.x) / 3 - x, (a.y + b.y + c.y) / 3 - d * 0.1, (a.z + b.z + c.z) / 3 - z)) < 0) n.multiplyScalar(-1);
            const first = this.pos.length / 3, tone = times(t, 0.8 + 0.3 * n.y + 0.2 * hash2(a.x * 90, c.z * 90));
            for (const q of [a, b, c]) this.vertex(q, n, -1, 0, tone, clamp(0.35 + q.y / d + 0.3 * n.y, 0.2, 1), x, z, 0.05);
            this.idx.push(first, first + 1, first + 2);
        };
        for (let j = 0; j < 3; j++) for (let i = 0; i < 5; i++) { const a = p[j * 5 + i], b = p[j * 5 + ((i + 1) % 5)], c = p[j * 5 + 5 + i], q = p[j * 5 + 5 + ((i + 1) % 5)]; if (j < 2) { face(a, b, c); face(b, q, c); } }
        for (let i = 1; i < 4; i++) face(p[0], p[i], p[i + 1]);
    }
    mesh(name: string): Mesh {
        const g = new BufferGeometry(), bytes = new Uint8Array(this.col.length);
        for (let i = 0; i < this.col.length; i++) bytes[i] = Math.round(clamp(i % 4 === 3 ? this.col[i] : Math.sqrt(Math.max(0, this.col[i])), 0, 1) * 255);
        g.setAttribute("position", new Float32BufferAttribute(this.pos, 3));
        g.setAttribute("normal", new Float32BufferAttribute(this.nor, 3));
        g.setAttribute("uv", new Float32BufferAttribute(this.uv, 2));
        g.setAttribute("color", new Uint8BufferAttribute(bytes, 4, true));
        g.setAttribute("_root", new Float32BufferAttribute(this.rootAt, 3));
        g.setIndex(this.idx);
        const m = new Mesh(g, new MeshStandardMaterial({ vertexColors: true }));
        m.name = "p_" + name;
        return m;
    }
}

type Spot = { x: number; z: number; turn: number; size: number };
const root = new Group(), report: string[] = [];
let total = 0;
function plantOut(name: string, patch: Patch, spots: Spot[]): void {
    root.add(patch.mesh(name));
    const n = Math.ceil(Math.max(3, spots.length) / 3) * 3, pos = new Float32Array(n * 3), spot = new Float32Array(n * 2), index = new Uint32Array(n);
    for (let i = 0; i < n; i++) {
        index[i] = i;
        pos[i * 3] = i;
        if (i >= spots.length) continue;
        const o = spots[i];
        pos[i * 3] = o.x;
        pos[i * 3 + 1] = groundHeight(o.x, o.z);
        pos[i * 3 + 2] = o.z;
        spot[i * 2] = o.turn;
        spot[i * 2 + 1] = o.size;
    }
    const g = new BufferGeometry(), m = new Mesh(g, new MeshBasicMaterial());
    g.setAttribute("position", new Float32BufferAttribute(pos, 3));
    g.setAttribute("_spot", new Float32BufferAttribute(spot, 2));
    g.setIndex(new Uint32BufferAttribute(index, 1));
    m.name = "s_" + name;
    root.add(m);
    total += (patch.idx.length / 3) * spots.length;
    report.push(`${name} ${spots.length} x ${patch.idx.length / 3}`);
}

// ---- What grows where -----------------------------------------------------------------------------------------------

const pick = (list: number[][], r: Rng): number[] => list[r.int(list.length)];
const bank = (x: number, z: number): number => riverDistance(x, z) - riverHalf();
/** Ground that people keep free: the river arch of the mill, the woodcutter's corner, the ends of the bridge. x, z, radius. */
const busy: number[][] = [[-12.0, 1.55, 2.5], [-28.6, 3.0, 3.4], [-31.6, -4.6, 1.6], [BRIDGE.x - BRIDGE.half - 1.4, BRIDGE.z, 2.6], [BRIDGE.x + BRIDGE.half + 1.4, BRIDGE.z, 2.6]];
const kept = (x: number, z: number): boolean => busy.some((q) => Math.hypot(x - q[0], z - q[1]) < q[2]);
const built = (x: number, z: number, room: number): boolean => {
    for (const s of sites) if (Math.hypot(x - s.x, z - s.z) < s.pad + room) return true;
    return false;
};

export default function bake(): Object3D {
    const r = new Rng(77);
    // Wheat, a metre square at a time: single stalks with nodding ears, and photographed handfuls between them.
    {
        const p = new Patch(), spots: Spot[] = [];
        for (let i = 0; i < 46; i++) {
            const x = r.spread(0.52), z = r.spread(0.52), a = r.next() * 6.283, h = r.range(0.84, 1.04), v = r.range(0.85, 1.15), ear = pick(sprays.ear, r);
            p.stalk(x, z, a, h - 0.14, 0.0055, times([0.4, 0.3, 0.125], v), 1.1);
            for (const e of [0, 1.35]) p.card(x, z, a + e, 0.29, 0.145, ear, times(TRUE, v, r.spread(0.05)), 1, 0, h - 0.17, 1.1);
        }
        for (let i = 0; i < 9; i++) p.card(((i % 3) - 1) * 0.33 + r.spread(0.12), (Math.floor(i / 3) - 1) * 0.33 + r.spread(0.12), i * 1.05 + r.spread(0.3), r.range(1.0, 1.14), 0.56, pick(sprays.wheat, r), times(TRUE, r.range(0.8, 1.05)), 2, r.spread(0.1), 0, 1.1);
        for (const f of fields) {
            if (f.kind !== "wheat") continue;
            const c = Math.cos(f.ry), s = Math.sin(f.ry);
            for (let u = -f.w / 2 + 0.6; u < f.w / 2 - 0.4; u += 0.98) for (let v0 = -f.d / 2 + 0.6; v0 < f.d / 2 - 0.4; v0 += 0.98) {
                // Every other row is shifted, so no lanes open up along the grid.
                const v = v0 + (Math.round(u / 0.98) % 2 === 0 ? 0.25 : -0.24), x = f.x + u * c + v * s, z = f.z - u * s + v * c;
                spots.push({ x, z, turn: Math.floor(hash2(u, v) * 4) * 1.5708 + f.ry, size: 0.9 + 0.13 * noise2(x / 6, z / 6) });
            }
        }
        plantOut("wheat", p, spots);
    }

    // Meadow flowers in drifts. Each mix has its own ground: open grass, field edges, shady banks, rough dry corners.
    const mixes: { name: string; list: number[][][]; high: number[]; n: number; wide: number; tries: number; want: (x: number, z: number, short: number) => number }[] = [
        { name: "daisy", list: [sprays.daisy, sprays.daisy, sprays.herb], high: [0.5, 0.56, 0.36], n: 10, wide: 1.5, tries: 4200, want: (x, z, short) => 0.95 * (1 - 0.5 * short) },
        { name: "poppy", list: [sprays.poppy, sprays.poppy, sprays.cornflower], high: [0.56, 0.6, 0.6], n: 8, wide: 1.7, tries: 4400, want: (x, z, short) => {
            let near = 0.55;
            for (const f of fields) if (f.kind === "wheat") near = Math.max(near, 1.5 * smooth(Math.hypot(f.w, f.d) * 0.5 + 9, Math.hypot(f.w, f.d) * 0.5 - 4, Math.hypot(x - f.x, z - f.z)));
            return near * (1 - 0.7 * short);
        } },
        { name: "buttercup", list: [sprays.buttercup, sprays.herb, sprays.buttercup], high: [0.44, 0.34, 0.5], n: 10, wide: 1.5, tries: 3800, want: (x, z, short) => (0.7 + 0.5 * smooth(18, 3, bank(x, z))) * (1 - 0.35 * short) },
        { name: "knapweed", list: [sprays.knapweed, sprays.cornflower, sprays.knapweed, sprays.thistle], high: [0.56, 0.56, 0.62, 1.0], n: 8, wide: 1.6, tries: 3600, want: (x, z, short) => 0.85 * (1 - 0.6 * short) },
        { name: "parsley", list: [sprays.parsley, sprays.parsley, sprays.tuft], high: [1.05, 0.9, 0.85], n: 5, wide: 1.1, tries: 4800, want: (x, z, short) => (0.35 + 0.9 * smooth(12, 2.5, bank(x, z)) + 0.8 * smooth(0.02, 0.2, forestDensity(x, z))) * (1 - 0.9 * short) },
        { name: "tuft", list: [sprays.tuft, sprays.tuft, sprays.tuft, sprays.sorrel], high: [0.78, 0.66, 0.85, 0.74], n: 9, wide: 1.3, tries: 3600, want: (x, z, short) => 0.75 * (1 - 0.97 * short) },
    ];
    mixes.forEach((m, k) => {
        const p = new Patch(), spots: Spot[] = [];
        for (let i = 0; i < m.n; i++) { const w = i % m.list.length, h = m.high[w] * r.range(0.8, 1.12), cell = pick(m.list[w], r); p.plant(r.spread(m.wide), r.spread(m.wide), r.next() * 3.14, h, (h * (cell[2] - cell[0]) * 4) / ((cell[3] - cell[1]) * 3), cell, times(TRUE, r.range(0.85, 1.1)), r); }
        for (let i = 0; i < m.tries; i++) {
            const x = (hash2(i, k * 9 + 1) - 0.5) * 236, z = (hash2(i, k * 9 + 5) - 0.5) * 236, drift = noise2(x / 15 + k * 13, z / 15 - k * 7) + 0.4 * noise2(x / 4, z / 4 + k), open = Math.hypot(x - 2, z - 42) < 22 ? 0.25 : 0;
            if (drift < 0.3 - open || pathWear(x, z) > 0.05 || fieldKind(x, z) > 0 || bank(x, z) < 1.2 || forestDensity(x, z) > 0.45 || hash2(i, k + 70) > m.want(x, z, tended(x, z))) continue;
            if (built(x, z, -1.5) || kept(x, z) || nearWall(x, z) < 0.3) continue;
            spots.push({ x, z, turn: hash2(i, 3) * 6.283, size: 0.8 + 0.45 * hash2(i, 8) });
        }
        plantOut(m.name, p, spots);
    });

    // Reeds and bulrushes along slack water.
    {
        // The washerwoman keeps her place free (src/life/folk.ts puts her where the bank meets the water).
        let wash = 12;
        while (wash > 3 && groundHeight(wash, 6.4) > 0.16) wash -= 0.1;
        const p = new Patch(), spots: Spot[] = [];
        for (let i = 0; i < 6; i++) { const h = r.range(1.15, 1.85); p.plant(r.spread(0.5), r.spread(0.42), r.next() * 3.14, h, h * 0.5, pick(sprays.reed, r), times(TRUE, r.range(0.8, 1.1)), r, 3); }
        for (let i = 0; i < 9000; i++) {
            const x = (hash2(i, 21) - 0.5) * 170 + 15, z = (hash2(i, 22) - 0.5) * 190, d = bank(x, z);
            if (d < -0.8 || d > 0.55 || noise2(x / 9 + 3, z / 9) < 0.02 || pathWear(x, z) > 0.1) continue;
            if ((Math.abs(x - 2.5) < 13 && Math.abs(z + 22) < 4) || (x < -4 && Math.abs(z - 6) < 4.5) || Math.hypot(x + 6, z - 29.5) < 3.4 || Math.hypot(x - wash + 0.6, z - 6.9) < 3.9) continue;
            spots.push({ x, z, turn: hash2(i, 4) * 6.283, size: 0.75 + 0.45 * hash2(i, 6) });
        }
        plantOut("reed", p, spots);
    }

    // Nettles, docks and uncut grass at the foot of walls and fences.
    {
        const nettle = new Patch(), dock = new Patch(), verge = new Patch(), spots: Spot[][] = [[], [], []];
        for (let i = 0; i < 7; i++) { const h = r.range(0.62, 1.05); nettle.plant(r.spread(0.42), r.spread(0.3), r.next() * 3.14, h, h * 0.52, pick(sprays.nettle, r), times(NETTLE, r.range(0.85, 1.2)), r, 3); }
        for (let i = 0; i < 3; i++) nettle.plant(r.spread(0.5), r.spread(0.35), r.next() * 3.14, 0.4, 0.4, pick(sprays.clump, r), times(TRUE, 0.9), r, 1);
        for (let k = 0; k < 3; k++) {
            const x = r.spread(0.35), z = r.spread(0.3), n = 7 + r.int(3);
            for (let i = 0; i < n; i++) dock.frond(x, z, i * 2.4 + r.spread(0.3), r.range(0.22, 0.42), r.range(0.09, 0.14), pick(sprays.dock, r), times(DOCK, r.range(0.85, 1.25)), r.range(0.5, 1.15), r.range(0.7, 1.5), 3, 0.9);
            if (k < 2) dock.plant(x, z, r.next() * 3, r.range(0.7, 0.95), 0.24, pick(sprays.sorrel, r), times(TRUE, 0.95), r);
        }
        for (let i = 0; i < 9; i++) { const w = r.next(), h = w < 0.6 ? r.range(0.3, 0.5) : r.range(0.55, 0.85), cell = pick(w < 0.6 ? sprays.clump : w < 0.82 ? sprays.tuft : sprays.parsley, r); verge.plant(r.spread(0.55), r.spread(0.22), r.next() * 3.14, h, w < 0.6 ? h : h * 0.5, cell, times(TRUE, r.range(0.85, 1.1)), r); }
        for (let i = 0; i < 380; i++) for (let j = 0; j < 380; j++) {
            const x = (i - 190 + hash2(i, j)) * 0.62, z = (j - 190 + hash2(j, i + 3)) * 0.62, k = cellOf(x, z);
            if (k < 0 || solid[k] !== 0) continue;
            const d = nearWall(x, z), kind = near.kind;
            if (d < 0.2 || d > 0.72 || kept(x, z) || pathWear(x, z) > 0.22 || bank(x, z) < 0.8 || fieldKind(x, z) > 0) continue;
            if ((x > RACE.x0 - 1.5 && x < RACE.x1 + 1 && Math.abs(z - RACE.z) < RACE.half + 0.8) || Math.hypot(x - SQUARE.x, z - SQUARE.z) < SQUARE.r) continue;
            let front = false;
            if (kind === 1) for (const s of sites) {
                const dx = x - s.x, dz = z - s.z;
                if (Math.hypot(dx, dz) < s.pad + 1) front = dx * Math.sin(s.ry) + dz * Math.cos(s.ry) > 1.5 && Math.abs(dx * Math.cos(s.ry) - dz * Math.sin(s.ry)) < 3.4;
            }
            const h = hash2(i + 0.3, j + 0.9), patch = noise2(x / 4.5 + 9, z / 4.5), lush = front ? 0.12 : kind === 1 ? 0.62 + 0.4 * patch : 0.7 + 0.3 * patch;
            if (h > lush) continue;
            const q = hash2(j + 0.4, i + 0.2), turn = hash2(i, j + 8) * 6.283, size = 0.75 + 0.45 * hash2(i + 9, j);
            if (q < (kind === 1 ? 0.24 : 0.12) + 0.34 * smooth(0.05, 0.5, patch)) spots[0].push({ x, z, turn, size: size * (front ? 0.6 : 1) });
            else if (q < (kind === 1 ? 0.62 : 0.4)) spots[1].push({ x, z, turn, size });
            else spots[2].push({ x, z, turn, size: size * (kind === 1 ? 0.8 : 1.05) });
        }
        plantOut("nettle", nettle, spots[0]);
        plantOut("dock", dock, spots[1]);
        plantOut("verge", verge, spots[2]);
    }

    // Low rosettes pressed into the turf beside paths and in yards: plantain, dandelion, clover.
    {
        const p = new Patch(), spots: Spot[] = [];
        for (let i = 0; i < 7; i++) p.flat(r.spread(0.6), r.spread(0.6), r.next() * 6.28, 0.26, 0.26, sprays.rosette[i % 4], times(TRUE, r.range(0.85, 1.15)), 0.025 + 0.012 * r.next(), 0.05);
        for (let i = 0; i < 3; i++) { const x = r.spread(0.5), z = r.spread(0.5); for (let k = 0; k < 7; k++) p.frond(x, z, k * 2.4, r.range(0.1, 0.17), 0.045, pick(sprays.blade, r), times([0.09, 0.115, 0.02], r.range(0.8, 1.2)), r.range(0.25, 0.7), 0.8, 2, 0.9); }
        for (let i = 0; i < 14000 && spots.length < 1500; i++) {
            const x = (hash2(i, 41) - 0.5) * 190 + 8, z = (hash2(i, 42) - 0.5) * 190, wear = pathWear(x, z);
            if (wear > 0.42 || fieldKind(x, z) > 0 || bank(x, z) < 1.5 || tended(x, z) < 0.55 - (wear > 0.03 ? 0.4 : 0) || hash2(i, 43) > 0.35 + 0.65 * smooth(0.02, 0.15, wear)) continue;
            const k = cellOf(x, z);
            if (k >= 0 && solid[k] !== 0) continue;
            spots.push({ x, z, turn: hash2(i, 44) * 6.283, size: 0.8 + 0.4 * hash2(i, 45) });
        }
        plantOut("rosette", p, spots);
    }

    // Ferns in the woods and under the trees by the water.
    {
        const p = new Patch(), spots: Spot[] = [];
        for (let k = 0; k < 2; k++) { const x = r.spread(0.45), z = r.spread(0.45), n = 9; for (let i = 0; i < n; i++) p.frond(x, z, (i / n) * 6.283 + r.spread(0.25), r.range(0.55, 0.85), r.range(0.15, 0.2), pick(sprays.fern, r), times(FERN, r.range(0.8, 1.25), r.spread(0.08)), r.range(0.95, 1.25), r.range(1.0, 1.7), 4, 0.8); }
        for (let i = 0; i < 9000 && spots.length < 1300; i++) {
            const x = (hash2(i, 51) - 0.5) * 300, z = (hash2(i, 52) - 0.5) * 300, f = forestDensity(x, z), d = bank(x, z);
            if (Math.abs(x) > 126 || Math.abs(z) > 126 || pathWear(x, z) > 0.04 || d < 1.6 || fieldKind(x, z) > 0 || noise2(x / 8, z / 8 + 6) < (f > 0.25 ? -0.15 : 0.35)) continue;
            if (f < 0.12 && !(d < 6 && z < -45)) continue;
            spots.push({ x, z, turn: hash2(i, 53) * 6.283, size: 0.75 + 0.6 * hash2(i, 54) });
        }
        plantOut("fern", p, spots);
    }

    // Fallen leaves under trees, along the edges of paths and in corners; straw where it is handled.
    {
        const heap = new Patch(), strays = new Patch(), straw = new Patch(), a: Spot[] = [], b: Spot[] = [], c: Spot[] = [];
        heap.flat(0, 0, 0, 1.0, 1.0, sprays.litter[0], times(TRUE, 1), 0.018);
        for (let i = 0; i < 10; i++) { const w = r.int(4); strays.flat(r.spread(0.8), r.spread(0.8), r.next() * 6.28, r.range(0.055, 0.085), r.range(0.055, 0.085), sprays.leaf[w], w < 2 ? times([0.34, 0.15, 0.065], r.range(0.6, 1.2)) : times(w === 2 ? [0.2, 0.24, 0.05] : [0.3, 0.22, 0.035], r.range(0.6, 1.1)), 0.016, r.spread(0.35)); }
        straw.flat(0, 0, 0, 1.25, 1.25, sprays.straw[0], times(TRUE, 1), 0.02);
        for (const t of trees) {
            const k = kinds[t.kind], reach = k.wide * t.wide;
            if (k.trunk === 0 || Math.abs(t.x) > 122 || Math.abs(t.z) > 122) continue;
            const n = Math.round((t.crowd > 0.3 ? 4 : 7) * t.wide * (t.turning ? 2.2 : 1));
            for (let i = 0; i < n; i++) {
                const q = Math.sqrt(hash2(t.x + i, 1.1)) * reach * 1.05, an = hash2(t.z, i + 0.7) * 6.283, x = t.x + Math.cos(an) * q, z = t.z + Math.sin(an) * q;
                if (bank(x, z) < 0.5 || fieldKind(x, z) > 0) continue;
                const k2 = cellOf(x, z);
                if (k2 >= 0 && solid[k2] !== 0) continue;
                a.push({ x, z, turn: an * 3, size: 0.8 + 0.7 * hash2(x, z) });
            }
        }
        for (let i = 0; i < 12000 && b.length < 1200; i++) {
            const x = (hash2(i, 61) - 0.5) * 170 + 8, z = (hash2(i, 62) - 0.5) * 190, wear = pathWear(x, z);
            if (wear < 0.12 || bank(x, z) < 1 || hash2(i, 63) > 0.25 + 0.6 * smooth(0.9, 0.3, wear) + 0.5 * smooth(0.1, 0.6, noise2(x / 6, z / 6))) continue;
            b.push({ x, z, turn: hash2(i, 64) * 6.283, size: 0.8 + 0.5 * hash2(i, 65) });
        }
        const heaps: number[][] = [[66.5, 17.5, 4.2, 26], [70, 13.6, 3.6, 18], [68.5, 21.5, 3.6, 18], [-60, 45, 4, 20], [50.8, 5.4, 3, 12], [64.8, 4.2, 4, 18], [site("barn").x, site("barn").z, 8.5, 42], [site("granary").x, site("granary").z, 6, 24], [-23, 3, 3.5, 9], [26.5, -27, 4, 9]];
        for (const s of stalls) heaps.push([s.x, s.z, 2.6, 7]);
        for (const h of heaps) for (let i = 0; i < h[3]; i++) {
            const q = Math.sqrt(hash2(h[0] + i, 2.2)) * h[2], an = hash2(h[1], i) * 6.283, x = h[0] + Math.cos(an) * q, z = h[1] + Math.sin(an) * q, k = cellOf(x, z);
            if (k >= 0 && solid[k] !== 3) c.push({ x, z, turn: an * 5, size: 0.7 + 0.7 * hash2(x, z) });
        }
        plantOut("litter", heap, a);
        plantOut("strays", strays, b);
        plantOut("straw", straw, c);
    }

    // Loose stones along the edges of roads and by the water.
    {
        const p = new Patch(), spots: Spot[] = [], colours: Tint[] = [[0.2, 0.185, 0.165], [0.24, 0.205, 0.16], [0.145, 0.125, 0.105], [0.29, 0.265, 0.23]];
        for (let i = 0; i < 17; i++) { const q = Math.pow(r.next(), 0.7) * 0.75, a = r.next() * 6.283; p.stone(Math.cos(a) * q, Math.sin(a) * q, 0.016 + 0.06 * Math.pow(r.next(), 2.6), times(colours[r.int(4)], r.range(0.8, 1.15)), r); }
        for (let i = 0; i < 26000 && spots.length < 1500; i++) {
            const x = (hash2(i, 71) - 0.5) * 220 + 8, z = (hash2(i, 72) - 0.5) * 220, wear = pathWear(x, z), d = bank(x, z), edge = smooth(0.08, 0.3, wear) * smooth(0.95, 0.55, wear);
            if (d < 0.6 || fieldKind(x, z) > 0 || hash2(i, 73) > Math.max(edge * (0.5 + 0.6 * noise2(x / 2.4 + 3, z / 2.4)), 0.5 * smooth(2.4, 1.0, d), 0.045 * smooth(0.6, 0.95, wear))) continue;
            if (Math.abs(x - BRIDGE.x) < BRIDGE.half + 1 && Math.abs(z - BRIDGE.z) < 2.4) continue;
            spots.push({ x, z, turn: hash2(i, 74) * 6.283, size: 0.7 + 0.8 * hash2(i, 75) });
        }
        plantOut("stone", p, spots);
    }
    console.log(report.join(", "));
    console.log("triangles if all were drawn", Math.round(total));
    return root;
}

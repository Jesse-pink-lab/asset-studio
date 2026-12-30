// Construction kit for the bake scripts. Pieces are modelled once with clay/modeling, then laid one at a time,
// each with its own size, tint and texture offset, and gathered into one mesh per material.
import { BufferGeometry, Color, Float32BufferAttribute, Group, Mesh, MeshStandardMaterial, PlaneGeometry, Uint32BufferAttribute, Uint8BufferAttribute, Vector3 } from "three";
import * as s from "clay/modeling";
import { clamp, noise2, Rng } from "../../src/world/noise";

export type Shape = { pos: number[]; nor: number[]; idx: number[]; uv: number[] };
export type Tint = { r: number; g: number; b: number };

s.units("m");

export function shapeOf(part: s.Part): Shape {
    const mesh = part.mesh;
    if (!(mesh instanceof Mesh)) throw new Error("expected one solid");
    const g = mesh.geometry;
    const p = g.getAttribute("position")!, n = g.getAttribute("normal")!, u = g.getAttribute("uv")!, ix = g.getIndex()!;
    const out: Shape = { pos: [], nor: [], idx: [], uv: [] };
    for (let i = 0; i < p.count; i++) {
        out.pos.push(p.getX(i), p.getY(i), p.getZ(i));
        out.nor.push(n.getX(i), n.getY(i), n.getZ(i));
        out.uv.push(u.getX(i), u.getY(i));
    }
    for (let i = 0; i < ix.count; i++) out.idx.push(ix.getX(i));
    mesh.destroy();
    return out;
}

/** sRGB hex to a linear tint. */
export function hex(value: number): Tint {
    const c = new Color(value);
    return { r: c.r, g: c.g, b: c.b };
}
export function vary(t: Tint, rng: Rng, amount: number): Tint {
    const k = 1 + rng.spread(amount), w = rng.spread(amount * 0.3);
    return { r: t.r * k * (1 + w), g: t.g * k, b: t.b * k * (1 - w) };
}
export function blendTint(a: Tint, b: Tint, f: number): Tint {
    return { r: a.r + (b.r - a.r) * f, g: a.g + (b.g - a.g) * f, b: a.b + (b.b - a.b) * f };
}

export class Batch {
    pos: number[] = [];
    nor: number[] = [];
    uv: number[] = [];
    col: number[] = [];
    idx: number[] = [];
    /** How far off its surface a vertex stands when `shaded` (build.ts) looks at the sky from it. Vertices not listed use a small default. */
    lift = new Map<number, number>();

    /** Adds one vertex and returns its number. */
    add(p: Vector3, n: Vector3, u: number, v: number, t: Tint, lift = 0): number {
        const k = this.pos.length / 3;
        this.pos.push(p.x, p.y, p.z);
        this.nor.push(n.x, n.y, n.z);
        this.uv.push(u, v);
        this.col.push(t.r, t.g, t.b, 1);
        if (lift > 0) this.lift.set(k, lift);
        return k;
    }

    /**
     * Lays a shape with its axes along x, y and z (world vectors of unit length) and its size scaled by (sx, sy, sz).
     * Texture coordinates come from a box projection of the scaled piece, so grain runs along its Y.
     */
    lay(shape: Shape, o: Vector3, x: Vector3, y: Vector3, z: Vector3, sx: number, sy: number, sz: number, t: Tint, u0: number, v0: number): void {
        const base = this.pos.length / 3;
        const n = shape.pos.length / 3;
        const ix = 1 / sx, iy = 1 / sy, iz = 1 / sz;
        for (let i = 0; i < n; i++) {
            const px = shape.pos[i * 3] * sx, py = shape.pos[i * 3 + 1] * sy, pz = shape.pos[i * 3 + 2] * sz;
            this.pos.push(o.x + x.x * px + y.x * py + z.x * pz, o.y + x.y * px + y.y * py + z.y * pz, o.z + x.z * px + y.z * py + z.z * pz);
            let nx = shape.nor[i * 3] * ix, ny = shape.nor[i * 3 + 1] * iy, nz = shape.nor[i * 3 + 2] * iz;
            const l = 1 / Math.sqrt(nx * nx + ny * ny + nz * nz + 1e-12);
            nx *= l;
            ny *= l;
            nz *= l;
            this.nor.push(x.x * nx + y.x * ny + z.x * nz, x.y * nx + y.y * ny + z.y * nz, x.z * nx + y.z * ny + z.z * nz);
            const ax = Math.abs(nx), ay = Math.abs(ny), az = Math.abs(nz);
            if (ay > ax && ay > az) this.uv.push(px + u0, pz + v0);
            else if (ax > az) this.uv.push(pz + u0 + 0.37, py + v0);
            else this.uv.push(px + u0, py + v0);
            this.col.push(t.r, t.g, t.b, 1);
        }
        for (const k of shape.idx) this.idx.push(base + k);
    }

    /** Adds a shape as modelled, with its own texture coordinates. */
    raw(shape: Shape, t: Tint, u0 = 0, v0 = 0): void {
        const base = this.pos.length / 3;
        const n = shape.pos.length / 3;
        for (let i = 0; i < n; i++) {
            this.pos.push(shape.pos[i * 3], shape.pos[i * 3 + 1], shape.pos[i * 3 + 2]);
            this.nor.push(shape.nor[i * 3], shape.nor[i * 3 + 1], shape.nor[i * 3 + 2]);
            this.uv.push(shape.uv[i * 2] + u0, shape.uv[i * 2 + 1] + v0);
            this.col.push(t.r, t.g, t.b, 1);
        }
        for (const k of shape.idx) this.idx.push(base + k);
    }
}

// ---- Prototype pieces -------------------------------------------------------------------------------------------

/** Unit block, centred, with bevelled and knocked-about corners. */
function block(seed: number, bevel: number, rough: number): Shape {
    const b = s.box("block" + seed, 1, 1, 1);
    s.chamfer(b, bevel);
    const sh = shapeOf(b);
    for (let i = 0; i < sh.pos.length; i += 3) {
        const x = sh.pos[i], y = sh.pos[i + 1] - 0.5, z = sh.pos[i + 2];
        const k = seed * 17.3;
        // The same corner always moves the same way, so bevels stay closed.
        const cx = x > 0 ? 1 : 0, cy = y > 0 ? 1 : 0, cz = z > 0 ? 1 : 0;
        sh.pos[i] = x + rough * noise2(cy * 3.1 + k, cz * 5.7 + cx * 2.3 + k);
        sh.pos[i + 1] = y + rough * noise2(cx * 4.3 + k + 9, cz * 3.9 + cy * 1.7 + k);
        sh.pos[i + 2] = z + rough * noise2(cx * 2.9 + k + 21, cy * 4.7 + cz * 2.1 + k);
    }
    return sh;
}
export const blocks: Shape[] = [];
for (let i = 0; i < 14; i++) blocks.push(block(i + 1, 0.1 + 0.05 * (i % 3), 0.13));
export const cleanBlocks: Shape[] = [];
for (let i = 0; i < 6; i++) cleanBlocks.push(block(i + 40, 0.05, 0.035));

/** Unit-length timber along Y from 0 to 1, with worn long edges and a slight wander. */
function timber(seed: number, cuts: number, wander: number): Shape {
    const p = s.extrude("timber" + seed, s.rect(1, 1, 0, 0.1), 1);
    s.refine(p, { axis: "+Z", step: 1 / cuts });
    const sh = shapeOf(p);
    for (let i = 0; i < sh.pos.length; i += 3) {
        const y = sh.pos[i + 1];
        const k = seed * 7.7, w = wander * Math.sin(y * Math.PI);
        const fat = 1 + 0.07 * noise2(y * 4 + k, k);
        sh.pos[i] = sh.pos[i] * fat + w * noise2(y * 2.2 + k, 3.3);
        sh.pos[i + 2] = sh.pos[i + 2] * fat + w * noise2(y * 2.2 + k, 8.8);
    }
    return sh;
}
export const timbers: Shape[] = [];
for (let i = 0; i < 6; i++) timbers.push(timber(i + 1, 7, 0.5));
export const planks: Shape[] = [];
for (let i = 0; i < 5; i++) planks.push(timber(i + 20, 3, 0.12));

/** Split-oak shingle: hangs from its top edge at the origin down -Y, thickest at the tail. */
function shingle(seed: number): Shape {
    const p = s.extrude("shingle" + seed, s.rect(1, 1), 1);
    const sh = shapeOf(p);
    for (let i = 0; i < sh.pos.length; i += 3) {
        const x = sh.pos[i], y = sh.pos[i + 1] - 1, z = sh.pos[i + 2];
        const tail = y < -0.5 ? 1 : 0;
        sh.pos[i] = x * (tail > 0 ? 0.97 : 1);
        sh.pos[i + 1] = y + tail * 0.07 * noise2(seed * 3.3 + (x > 0 ? 4 : 0), seed);
        sh.pos[i + 2] = (z + 0.5) * (tail > 0 ? 1 : 0.45) + tail * 0.35 * noise2(seed * 5.1 + (x > 0 ? 3 : 0), 7);
    }
    return sh;
}
export const shingles: Shape[] = [];
for (let i = 0; i < 6; i++) shingles.push(shingle(i + 1));

const straws: Shape[] = [];
s.detail(3, () => { straws.push(shapeOf(s.cone("straw", 1, 1, 0.25))); });

/** Pointed leaf along +Y, folded at the rib. */
export const leaf: Shape = shapeOf(s.surface("leaf", (u, v, out) => {
    const w = 0.5 * Math.sin(Math.PI * Math.min(1, 0.08 + v * 0.92)) * (1 - v * 0.25);
    out.set((u - 0.5) * 2 * w, -0.16 * Math.abs(u - 0.5) * 2 * w - 0.12 * v * v, v);
}, 2, 3));
export const bead: Shape[] = [];
s.detail(5, () => { bead.push(shapeOf(s.sphere("bead", 1))); });
export const rod: Shape[] = [];
s.detail(7, () => { rod.push(shapeOf(s.cylinder("rod", 1, 1))); });
export const disc: Shape[] = [];
s.detail(20, () => { disc.push(shapeOf(s.cylinder("disc", 1, 1))); });
export const ball: Shape[] = [];
s.detail(12, () => { ball.push(shapeOf(s.sphere("ball", 1))); });

// ---- Placement helpers -------------------------------------------------------------------------------------------

const X = new Vector3(), Y = new Vector3(), Z = new Vector3(), O = new Vector3();

export class Model {
    batches = new Map<string, Batch>();
    rng: Rng;
    /** Local frame that later pieces are measured in. */
    private ox = 0; private oy = 0; private oz = 0; private c = 1; private s = 0;
    constructor(seed: number) { this.rng = new Rng(seed); }

    batch(look: string): Batch {
        const found = this.batches.get(look);
        if (found !== undefined) return found;
        const made = new Batch();
        this.batches.set(look, made);
        return made;
    }
    /** Moves the working frame: origin plus a turn about Y in radians. */
    frame(x: number, y: number, z: number, turn: number): void {
        const c = Math.cos(this.whole), n = Math.sin(this.whole);
        this.ox = this.wx + x * c + z * n;
        this.oy = y;
        this.oz = this.wz - x * n + z * c;
        this.c = Math.cos(turn + this.whole);
        this.s = Math.sin(turn + this.whole);
    }
    private wx = 0; private wz = 0; private whole = 0;
    /** Everything laid inside `f`, frames and all, is turned about Y and shifted as one piece. */
    within(x: number, z: number, turn: number, f: () => void): void {
        this.wx = x;
        this.wz = z;
        this.whole = turn;
        this.frame(0, 0, 0, 0);
        f();
        this.wx = this.wz = this.whole = 0;
        this.frame(0, 0, 0, 0);
    }
    point(x: number, y: number, z: number, out: Vector3): Vector3 {
        return out.set(this.ox + x * this.c + z * this.s, this.oy + y, this.oz - x * this.s + z * this.c);
    }
    dir(x: number, y: number, z: number, out: Vector3): Vector3 {
        return out.set(x * this.c + z * this.s, y, -x * this.s + z * this.c);
    }

    /** Squared timber from a to b. `nx, nz` is the way its flat face looks. */
    beam(look: string, ax: number, ay: number, az: number, bx: number, by: number, bz: number, w: number, d: number, t: Tint, nx = 0, nz = 1, ny = 0): void {
        const r = this.rng;
        this.point(ax, ay, az, O);
        this.dir(bx - ax, by - ay, bz - az, Y);
        const len = Y.length();
        Y.multiplyScalar(1 / len);
        this.dir(nx, ny, nz, Z);
        X.crossVectors(Y, Z).normalize();
        Z.crossVectors(X, Y).normalize();
        const set = len < 0.9 || d < 0.05 ? planks : timbers;
        this.batch(look).lay(set[r.int(set.length)], O, X, Y, Z, w, len, d, vary(t, r, 0.16), r.next() * 7, r.next() * 7);
    }
    /** Block with its centre at (x, y, z), turned about Y. */
    block(look: string, x: number, y: number, z: number, sx: number, sy: number, sz: number, t: Tint, turn = 0, tilt = 0, clean = false): void {
        const r = this.rng;
        this.point(x, y, z, O);
        const c = Math.cos(turn), sn = Math.sin(turn), ct = Math.cos(tilt), st = Math.sin(tilt);
        this.dir(c * ct, st, -sn * ct, X);
        this.dir(-c * st, ct, sn * st, Y);
        this.dir(sn, 0, c, Z);
        const set = clean ? cleanBlocks : blocks;
        this.batch(look).lay(set[r.int(set.length)], O, X, Y, Z, sx, sy, sz, vary(t, r, 0.2), r.next() * 9, r.next() * 9);
    }
    /** Round pole or rope between two points. */
    pole(look: string, ax: number, ay: number, az: number, bx: number, by: number, bz: number, d: number, t: Tint): void {
        const r = this.rng;
        this.point(ax, ay, az, O);
        this.dir(bx - ax, by - ay, bz - az, Y);
        const len = Y.length();
        Y.multiplyScalar(1 / len);
        if (Math.abs(Y.y) > 0.9) Z.set(1, 0, 0); else Z.set(0, 1, 0);
        X.crossVectors(Y, Z).normalize();
        Z.crossVectors(X, Y).normalize();
        this.batch(look).lay(rod[0], O, X, Y, Z, d, len, d, vary(t, r, 0.12), r.next() * 5, r.next() * 5);
    }
    /** Any shape, upright, turned about Y. */
    place(look: string, shape: Shape, x: number, y: number, z: number, sx: number, sy: number, sz: number, t: Tint, turn = 0): void {
        this.point(x, y, z, O);
        this.dir(Math.cos(turn), 0, -Math.sin(turn), X);
        Y.set(0, 1, 0);
        this.dir(Math.sin(turn), 0, Math.cos(turn), Z);
        const r = this.rng;
        this.batch(look).lay(shape, O, X, Y, Z, sx, sy, sz, t, r.next() * 5, r.next() * 5);
    }
    /** Any shape along an arbitrary direction (its +Y) with a chosen facing (its +Z). */
    aim(look: string, shape: Shape, x: number, y: number, z: number, dx: number, dy: number, dz: number, fx: number, fy: number, fz: number, sx: number, sy: number, sz: number, t: Tint): void {
        this.point(x, y, z, O);
        this.dir(dx, dy, dz, Y).normalize();
        this.dir(fx, fy, fz, Z);
        X.crossVectors(Y, Z).normalize();
        Z.crossVectors(X, Y).normalize();
        const r = this.rng;
        this.batch(look).lay(shape, O, X, Y, Z, sx, sy, sz, t, r.next() * 5, r.next() * 5);
    }

    /**
     * Coursed rubble along a straight run. (x, z) is the left end seen from outside, (dx, dz) the unit direction along it,
     * and the outside is to the right-hand normal (dz, -dx) turned out by `out`.
     */
    wall(look: string, x: number, y: number, z: number, dx: number, dz: number, length: number, height: number, thick: number, t: Tint, options: {
        course?: number; stone?: number; skip?: (u: number, v: number, w: number, h: number) => boolean; top?: (u: number) => number; mortar?: Tint; rough?: number; quoins?: boolean; core?: boolean;
    }): void {
        const r = this.rng;
        const course = options.course ?? 0.24, avg = options.stone ?? 0.42, rough = options.rough ?? 0.035;
        const skip = options.skip, top = options.top;
        const nx = -dz, nz = dx;
        let v = 0, row = 0;
        while (v < height - 0.03) {
            const h = Math.min(height - v, course * r.range(0.72, 1.3));
            let u = 0;
            while (u < length - 0.02) {
                let w = Math.min(length - u, avg * r.range(0.6, 1.5));
                if (length - u - w < 0.16) w = length - u;
                const edge = options.quoins === true && (u < 0.01 || u + w > length - 0.01);
                const mid = u + w * 0.5;
                const roof = top === undefined ? 1e9 : top(mid);
                const blocked = skip !== undefined && skip(u, v, w, h);
                if (v + h * 0.4 < roof && !blocked) {
                    const push = r.spread(rough) + (edge ? 0.02 : 0);
                    this.point(x + dx * mid + nx * push, y + v + h * 0.5, z + dz * mid + nz * push, O);
                    this.dir(dx, r.spread(0.03), dz, X).normalize();
                    Y.set(0, 1, 0);
                    this.dir(-nx, 0, -nz, Z);
                    X.crossVectors(Y, Z).normalize();
                    const tone = edge ? { r: t.r * 1.16, g: t.g * 1.14, b: t.b * 1.1 } : t;
                    this.batch(look).lay(blocks[r.int(blocks.length)], O, X, Y, Z, w * 0.985, h * 0.975, thick, vary(tone, r, 0.24), r.next() * 9, r.next() * 9);
                }
                u += w;
            }
            v += h;
            row++;
        }
        if (options.core !== false && skip === undefined && top === undefined) {
            const m = options.mortar ?? { r: t.r * 0.62, g: t.g * 0.58, b: t.b * 0.5 };
            this.block(look, x + dx * length * 0.5, y + height * 0.5, z + dz * length * 0.5, length * 0.985, height * 0.97, thick * 0.8, m, Math.atan2(-dz, dx), 0, true);
        }
    }

    /** Flat sheet between four corners (a b c d anticlockwise from outside), split into cells for shading and wear. */
    sheet(look: string, a: Vector3, b: Vector3, c: Vector3, d: Vector3, cell: number, t: Tint, warp: number, tint?: (u: number, v: number) => number): void {
        const w = a.distanceTo(b), h = a.distanceTo(d);
        const nu = Math.max(1, Math.ceil(w / cell)), nv = Math.max(1, Math.ceil(h / cell));
        const r = this.rng;
        const u0 = r.next() * 9, v0 = r.next() * 9;
        const ab = new Vector3().subVectors(b, a), ad = new Vector3().subVectors(d, a);
        const n = new Vector3().crossVectors(ab, ad).normalize();
        const batch = this.batch(look);
        const base = batch.pos.length / 3;
        const p = new Vector3(), q = new Vector3(), e = new Vector3();
        for (let j = 0; j <= nv; j++) {
            for (let i = 0; i <= nu; i++) {
                const u = i / nu, v = j / nv;
                p.copy(a).lerp(b, u);
                q.copy(d).lerp(c, u);
                p.lerp(q, v);
                const inner = i > 0 && i < nu && j > 0 && j < nv ? 1 : 0;
                const bulge = inner * warp * noise2(p.x * 1.1 + p.z * 1.3 + u0, p.y * 1.2 + v0);
                p.addScaledVector(n, bulge);
                this.point(p.x, p.y, p.z, e);
                batch.pos.push(e.x, e.y, e.z);
                this.dir(n.x, n.y, n.z, e);
                batch.nor.push(e.x, e.y, e.z);
                batch.uv.push(u * w + u0, v * h + v0);
                const k = tint === undefined ? 1 : tint(u, v);
                batch.col.push(t.r * k, t.g * k, t.b * k, 1);
            }
        }
        const side = nu + 1;
        for (let j = 0; j < nv; j++) {
            for (let i = 0; i < nu; i++) {
                const k = base + j * side + i;
                batch.idx.push(k, k + 1, k + side, k + 1, k + side + 1, k + side);
            }
        }
    }

    /** Straw laid over a point: direction down the slope, lifted a little off the surface. */
    straw(look: string, p: Vector3, down: Vector3, up: Vector3, len: number, wide: number, t: Tint): void {
        X.crossVectors(down, up).normalize();
        const r = this.rng;
        this.batch(look).lay(straws[0], p, X, down, up, wide, len, wide, vary(t, r, 0.28), r.next() * 5, r.next() * 5);
    }

    /** Bends the finished model a little, the way old frames settle. */
    settle(amount: number, seed: number): void {
        for (const b of this.batches.values()) {
            for (let i = 0; i < b.pos.length; i += 3) {
                const x = b.pos[i], y = b.pos[i + 1], z = b.pos[i + 2];
                const k = clamp(y / 4, 0, 1.6) * amount;
                b.pos[i] = x + k * noise2(y * 0.23 + seed, z * 0.16 + seed);
                b.pos[i + 2] = z + k * noise2(x * 0.17 + seed + 9, y * 0.21 + seed);
                b.pos[i + 1] = y + k * 0.7 * noise2(x * 0.24 + seed + 4, z * 0.24 + seed + 13);
            }
        }
    }

    /** Builds the meshes. `shade` bakes how open each vertex is to the sky into colour alpha. */
    finish(name: string, shade: { radius: number; samples?: number; ground?: boolean; blockers?: Mesh[] } | undefined): Group {
        const root = new Group();
        root.name = name;
        const meshes: Mesh[] = [];
        for (const [look, b] of this.batches) {
            if (b.idx.length === 0) continue;
            const g = new BufferGeometry();
            g.setAttribute("position", new Float32BufferAttribute(new Float32Array(b.pos), 3));
            g.setAttribute("normal", new Float32BufferAttribute(new Float32Array(b.nor), 3));
            g.setAttribute("uv", new Float32BufferAttribute(new Float32Array(b.uv), 2));
            g.setIndex(new Uint32BufferAttribute(new Uint32Array(b.idx), 1));
            const m = new Mesh(g, new MeshStandardMaterial({ vertexColors: true }));
            m.name = look;
            root.add(m);
            meshes.push(m);
        }
        let open: ReturnType<typeof s.bakeVertexAO> | undefined = undefined;
        if (shade !== undefined) {
            const blockers = [...meshes, ...(shade.blockers ?? [])];
            if (shade.ground !== false) {
                const ground = new Mesh(new PlaneGeometry(60, 60), new MeshStandardMaterial());
                ground.rotation.x = -Math.PI / 2;
                blockers.push(ground);
            }
            open = s.bakeVertexAO(meshes, { radius: shade.radius, samples: shade.samples ?? 40, blockers, smooth: 0 });
        }
        for (let m = 0; m < meshes.length; m++) {
            const b = this.batches.get(meshes[m].name)!;
            const n = b.col.length;
            const bytes = new Uint8Array(n);
            for (let i = 0; i < n; i++) {
                let v = b.col[i];
                if (i % 4 === 3 && open !== undefined) {
                    v = open[m].getX(Math.floor(i / 4));
                    // Loose straw would leave burn marks on the thatch under it.
                    if (meshes[m].name === "thatch") v = 0.52 + 0.48 * v;
                    // Fruit and leaves let light through and lie loosely.
                    if (meshes[m].name === "leafy" || meshes[m].name === "cabbage") v = 0.6 + 0.4 * v;
                }
                // Colour is stored with a square root so dark tints keep their steps.
                bytes[i] = Math.round(clamp(i % 4 === 3 ? v : Math.sqrt(Math.max(0, v)), 0, 1) * 255);
            }
            meshes[m].geometry.setAttribute("color", new Uint8BufferAttribute(bytes, 4, true));
        }
        return root;
    }
    triangles(): number {
        let n = 0;
        for (const b of this.batches.values()) n += b.idx.length / 3;
        return n;
    }
}

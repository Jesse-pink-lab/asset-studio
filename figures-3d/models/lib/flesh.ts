// Skinned creatures: surfaces and sculpted fields gathered into one mesh with colours and bone weights.
import { Bone, Box3, BufferGeometry, Float32BufferAttribute, Group, Matrix4, Mesh, MeshStandardMaterial, PlaneGeometry, Skeleton, SkinnedMesh, Uint16BufferAttribute, Uint32BufferAttribute, Vector3 } from "three";
import * as s from "clay/modeling";
import { clamp } from "../../src/world/noise";
import { Shape, shapeOf, Tint } from "./kit";

export type Weight = { bone: string; w: number };
export type Weigh = (x: number, y: number, z: number) => Weight[];
export type Paint = (x: number, y: number, z: number, t: Tint) => Tint;
/** One ring of a tube: centre, half width along its X and Z, and how deep its folds are. */
export type Ring = { x: number; y: number; z: number; a: number; b: number; fold?: number };

export function mixRing(a: Ring, b: Ring, t: number): Ring {
    return { x: a.x + (b.x - a.x) * t, y: a.y + (b.y - a.y) * t, z: a.z + (b.z - a.z) * t, a: a.a + (b.a - a.a) * t, b: a.b + (b.b - a.b) * t, fold: (a.fold ?? 0) + ((b.fold ?? 0) - (a.fold ?? 0)) * t };
}
function smoothRing(rings: Ring[], v: number): Ring {
    const f = clamp(v, 0, 1) * (rings.length - 1), i = Math.min(rings.length - 2, Math.floor(f)), t = f - i;
    const p0 = rings[Math.max(0, i - 1)], p1 = rings[i], p2 = rings[i + 1], p3 = rings[Math.min(rings.length - 1, i + 2)];
    const c = (a: number, b: number, d: number, e: number): number => 0.5 * (2 * b + (d - a) * t + (2 * a - 5 * b + 4 * d - e) * t * t + (3 * b - a - 3 * d + e) * t * t * t);
    return {
        x: c(p0.x, p1.x, p2.x, p3.x), y: c(p0.y, p1.y, p2.y, p3.y), z: c(p0.z, p1.z, p2.z, p3.z),
        a: Math.max(0.001, c(p0.a, p1.a, p2.a, p3.a)), b: Math.max(0.001, c(p0.b, p1.b, p2.b, p3.b)), fold: Math.max(0, c(p0.fold ?? 0, p1.fold ?? 0, p2.fold ?? 0, p3.fold ?? 0)),
    };
}

export class Flesh {
    pos: number[] = []; nor: number[] = []; col: number[] = []; idx: number[] = [];
    private joints: Weight[][] = [];
    bones = new Map<string, Bone>();
    order: Bone[] = [];
    root = new Group();

    bone(name: string, parent: string | undefined, x: number, y: number, z: number): Bone {
        const b = new Bone();
        b.name = name;
        if (parent === undefined) {
            this.root.add(b);
            b.position.set(x, y, z);
        } else {
            const p = this.bones.get(parent)!;
            p.add(b);
            const w = p.getWorldPosition(new Vector3());
            b.position.set(x - w.x, y - w.y, z - w.z);
        }
        this.bones.set(name, b);
        this.order.push(b);
        return b;
    }
    add(sh: Shape, t: Tint, weigh: Weigh, paint?: Paint): void {
        const base = this.pos.length / 3;
        for (let i = 0; i < sh.pos.length; i += 3) {
            const x = sh.pos[i], y = sh.pos[i + 1], z = sh.pos[i + 2];
            this.pos.push(x, y, z);
            this.nor.push(sh.nor[i], sh.nor[i + 1], sh.nor[i + 2]);
            const c = paint === undefined ? t : paint(x, y, z, t);
            this.col.push(c.r, c.g, c.b);
            this.joints.push(weigh(x, y, z));
        }
        for (const k of sh.idx) this.idx.push(base + k);
    }
    /** Closed tube through rings, with sine folds that deepen where a ring asks for them. */
    tube(rings: Ring[], around: number, up: number, folds: number, t: Tint, weigh: Weigh, paint?: Paint, phase = 0, tilt?: (u: number, v: number) => number): void {
        const part = s.surface("tube", (u, v, out) => {
            const r = smoothRing(rings, v), a = u * Math.PI * 2;
            const f = 1 + (r.fold ?? 0) * (Math.sin(a * folds + phase) + 0.45 * Math.sin(a * (folds * 2 - 1) + 1.7 + phase + v * 3));
            const lift = tilt === undefined ? 0 : tilt(u, v);
            out.set(r.x + Math.cos(a) * r.a * f, -(r.z + Math.sin(a) * r.b * f), r.y + lift);
        }, around, up, { closedU: true });
        this.add(shapeOf(part), t, weigh, paint);
    }
    /** Tube whose rings stand square to a slanted limb. `ax, ay` is the limb's unit direction in the XY plane. */
    limb(rings: Ring[], ax: number, ay: number, around: number, up: number, folds: number, t: Tint, weigh: Weigh, paint?: Paint, phase = 0): void {
        const part = s.surface("limb", (u, v, out) => {
            const r = smoothRing(rings, v), a = u * Math.PI * 2;
            const f = 1 + (r.fold ?? 0) * (Math.sin(a * folds + phase) + 0.45 * Math.sin(a * (folds * 2 - 1) + 1.7 + phase + v * 3));
            const c = Math.cos(a) * r.a * f;
            out.set(r.x - ay * c, -(r.z + Math.sin(a) * r.b * f), r.y + ax * c);
        }, around, up, { closedU: true });
        this.add(shapeOf(part), t, weigh, paint);
    }
    /** The front of a tube only, for aprons. */
    panel(rings: Ring[], folds: number, t: Tint, weigh: Weigh, paint: Paint, phase: number): void {
        const part = s.surface("panel", (u, v, out) => {
            const r = smoothRing(rings, v), a = (0.5 + (u - 0.5) * 0.74) * Math.PI;
            const f = 1 + (r.fold ?? 0) * (Math.sin(a * folds + phase) + 0.45 * Math.sin(a * (folds * 2 - 1) + 1.7 + phase + 1.5));
            out.set(r.x + Math.cos(a) * r.a * f, -(r.z + Math.sin(a) * r.b * f), r.y);
        }, 30, 20, { thickness: 0.004 });
        this.add(shapeOf(part), t, weigh, paint);
    }
    /** Sculpted solid: `field` is a signed distance in metres, Y up. */
    sculpt(field: (x: number, y: number, z: number) => number, lo: Vector3, hi: Vector3, step: number, t: Tint, weigh: Weigh, paint?: Paint): void {
        const part = s.isosurface("sculpt", (x, y, z) => field(x, z, -y), new Box3(new Vector3(lo.x, -hi.z, lo.y), new Vector3(hi.x, -lo.z, hi.y)), step);
        this.add(shapeOf(part), t, weigh, paint);
    }
    /** Skin everything to the bones and bake soft contact shade into the colours. */
    finish(name: string, shadeRadius: number, ground = true): Group {
        const g = new BufferGeometry();
        g.setAttribute("position", new Float32BufferAttribute(new Float32Array(this.pos), 3));
        g.setAttribute("normal", new Float32BufferAttribute(new Float32Array(this.nor), 3));
        g.setIndex(new Uint32BufferAttribute(new Uint32Array(this.idx), 1));
        const probe = new Mesh(g, new MeshStandardMaterial({ side: 2 }));
        const blockers = [probe];
        if (ground) {
            const p = new Mesh(new PlaneGeometry(4, 4), new MeshStandardMaterial());
            p.rotation.x = -Math.PI / 2;
            blockers.push(p);
        }
        const open = s.bakeVertexAO([probe], { radius: shadeRadius, samples: 48, blockers, smooth: 1 })[0];
        const n = this.pos.length / 3;
        const col = new Float32Array(n * 3), si = new Uint16Array(n * 4), sw = new Float32Array(n * 4);
        const index = new Map<string, number>();
        for (let i = 0; i < this.order.length; i++) index.set(this.order[i].name, i);
        for (let i = 0; i < n; i++) {
            const k = 0.34 + 0.66 * Math.pow(clamp(open.getX(i) * 1.12, 0, 1), 0.85);
            // Natural dyes and hides are never fully saturated.
            const r = this.col[i * 3], gr = this.col[i * 3 + 1], bl = this.col[i * 3 + 2], l = r * 0.3 + gr * 0.55 + bl * 0.15;
            col[i * 3] = Math.max(0, l + (r - l) * 0.74) * k;
            col[i * 3 + 1] = Math.max(0, l + (gr - l) * 0.74) * k;
            col[i * 3 + 2] = Math.max(0, l + (bl - l) * 0.74) * k;
            const list = this.joints[i].filter((q) => q.w > 0.002).sort((a, b) => b.w - a.w).slice(0, 4);
            let sum = 0;
            for (const q of list) sum += q.w;
            for (let j = 0; j < list.length; j++) {
                si[i * 4 + j] = index.get(list[j].bone) ?? 0;
                sw[i * 4 + j] = list[j].w / sum;
            }
        }
        g.setAttribute("color", new Float32BufferAttribute(col, 3));
        g.setAttribute("skinIndex", new Uint16BufferAttribute(si, 4));
        g.setAttribute("skinWeight", new Float32BufferAttribute(sw, 4));
        const mesh = new SkinnedMesh(g, new MeshStandardMaterial({ vertexColors: true, roughness: 0.86, metalness: 0, side: 2 }));
        mesh.name = name + "_skin";
        this.root.add(mesh);
        this.root.name = name;
        mesh.bind(new Skeleton(this.order), new Matrix4());
        return this.root;
    }
}

export function capsule(x: number, y: number, z: number, ax: number, ay: number, az: number, bx: number, by: number, bz: number, ra: number, rb: number): number {
    const dx = bx - ax, dy = by - ay, dz = bz - az;
    const t = clamp(((x - ax) * dx + (y - ay) * dy + (z - az) * dz) / (dx * dx + dy * dy + dz * dz), 0, 1);
    const ex = x - ax - dx * t, ey = y - ay - dy * t, ez = z - az - dz * t;
    return Math.sqrt(ex * ex + ey * ey + ez * ez) - (ra + (rb - ra) * t);
}
export function egg(x: number, y: number, z: number, cx: number, cy: number, cz: number, rx: number, ry: number, rz: number): number {
    const qx = (x - cx) / rx, qy = (y - cy) / ry, qz = (z - cz) / rz;
    const k = Math.sqrt(qx * qx + qy * qy + qz * qz);
    return (k - 1) * Math.min(rx, ry, rz) * (k < 1 ? 1 : 0.9);
}
export function blend(a: number, b: number, k: number): number {
    const h = Math.max(k - Math.abs(a - b), 0) / k;
    return Math.min(a, b) - h * h * k * 0.25;
}
export function carve(a: number, b: number, k: number): number {
    const h = Math.max(k - Math.abs(a + b), 0) / k;
    return Math.max(a, -b) + h * h * k * 0.25;
}

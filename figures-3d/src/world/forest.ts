// Keeps every tree at the right level of detail. Trees near the camera are solids, chosen here as it moves; every tree has a flat picture as
// well, drawn in one go, which the graphics card shows only beyond the solids (src/render/glsl/tree.far.vert.glsl). Where they stand is worked
// out in src/world/planting.ts and baked by models/planting.ts.
import { BufferGeometry, Float32BufferAttribute, InstancedBufferAttribute, InstancedMesh, Matrix4, Mesh, Object3D, Quaternion, Vector3 } from "three";
import { assets, scene } from "clay";
import { barkMaterials, farMaterial, farView, leafMaterial } from "../render/foliage";
import { assign } from "../render/materials";
import { kinds } from "./species";

class Tree {
    lod = 3;
    slot = -1;
    constructor(readonly kind: number, readonly x: number, readonly y: number, readonly z: number, readonly wide: number, readonly tall: number, readonly turn: number, readonly crowd: number, readonly turning: boolean) {}
}
const trees: Tree[] = [];
/** Trunks to walk round: x, z, radius. */
export const trunks: number[][] = [];
{
    const list = assets.gltf("assets/models/planting.glb").scene.getObjectByName("planting");
    if (!(list instanceof Mesh)) throw new Error("no planting list");
    const p = list.geometry.getAttribute("position")!, a = list.geometry.getAttribute("_plant")!, b = list.geometry.getAttribute("_stand")!;
    for (let i = 0; i < p.count; i++) {
        const k = Math.round(a.getX(i));
        if (k < 0) continue;
        const t = new Tree(k, p.getX(i), p.getY(i), p.getZ(i), a.getY(i), a.getZ(i), a.getW(i), b.getX(i), b.getY(i) > 0.5), trunk = kinds[k].trunk;
        trees.push(t);
        if (trunk > 0 && Math.hypot(t.x, t.z) < 240) trunks.push([t.x, t.z, trunk * t.wide]);
    }
}

// ---- Levels of detail ----------------------------------------------------------------------------------------------

const REACH = [30, 74], ROOM = [24, 200, 1e9];
type Pool = { leaves: InstancedMesh; bark: InstancedMesh | undefined; held: Tree[]; cap: number };
const model = assets.gltf("assets/models/trees.glb").scene;
function geometry(name: string): BufferGeometry | undefined {
    const o: Object3D | undefined = model.getObjectByName(name);
    return o !== undefined && o instanceof Mesh ? o.geometry : undefined;
}
const m4 = new Matrix4(), pos = new Vector3(), quat = new Quaternion(), scl = new Vector3(), up = new Vector3(0, 1, 0);
/** A tree's place. How crowded it stands and whether it is turning travel along as a hair's breadth of difference between width and depth. */
function place(t: Tree, turn: number): Matrix4 { return m4.compose(pos.set(t.x, t.y, t.z), quat.setFromAxisAngle(up, turn), scl.set(t.wide, t.tall, t.wide * (1 - 0.02 * t.crowd - (t.turning ? 0.05 : 0)))); }

const pools: Pool[] = [];
for (let k = 0; k < kinds.length; k++) {
    const many = trees.filter((t) => t.kind === k).length;
    for (let lod = 0; lod < 3; lod++) {
        const g = geometry(`${kinds[k].id}_${lod}_leaves`), b = geometry(`${kinds[k].id}_${lod}_bark`), cap = Math.max(1, Math.min(many, ROOM[lod]));
        if (g === undefined) throw new Error("no geometry for " + kinds[k].id + lod);
        const leaves = new InstancedMesh(g, leafMaterial, cap), bark = b === undefined ? undefined : new InstancedMesh(b, barkMaterials[kinds[k].bark], cap);
        for (const o of [leaves, bark]) {
            if (o === undefined) continue;
            o.count = 0;
            o.visible = false;
            o.frustumCulled = false;
            assign(o, o === bark && lod > 0 ? { cast: false, sun: false } : {});
            scene.add(o);
        }
        pools.push({ leaves, bark, held: [], cap });
    }
}
/** Every tree as a picture. */
const card = new BufferGeometry(), about = new Float32Array(trees.length * 4);
card.setAttribute("position", new Float32BufferAttribute([-1, 0, 0, 1, 0, 0, 1, 1, 0, -1, 1, 0], 3));
card.setAttribute("normal", new Float32BufferAttribute([0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1], 3));
card.setIndex([0, 1, 2, 0, 2, 3]);
trees.forEach((t, i) => {
    about[i * 4] = t.kind;
    about[i * 4 + 1] = t.turn;
});
card.setAttribute("plant", new InstancedBufferAttribute(about, 4));
const pictures = new InstancedMesh(card, farMaterial, trees.length);
trees.forEach((t, i) => { pictures.setMatrixAt(i, place(t, 0)); });
pictures.frustumCulled = false;
assign(pictures, { cast: false, sun: false });
scene.add(pictures);

// Trees by squares of land, so that only those round the camera are looked at.
type Plot = { x: number; z: number; trees: Tree[]; live: boolean };
const LAND = 48, plots = new Map<string, Plot>();
for (const t of trees) {
    const i = Math.floor(t.x / LAND), j = Math.floor(t.z / LAND), key = i + "," + j, plot = plots.get(key);
    if (plot === undefined) plots.set(key, { x: (i + 0.5) * LAND, z: (j + 0.5) * LAND, trees: [t], live: false });
    else plot.trees.push(t);
}
const land: Plot[] = [];
plots.forEach((p: Plot) => { land.push(p); });

function write(p: Pool, slot: number, t: Tree): void {
    place(t, t.turn);
    p.leaves.setMatrixAt(slot, m4);
    if (p.bark !== undefined) p.bark.setMatrixAt(slot, m4);
}
function resize(p: Pool): void {
    for (const o of [p.leaves, p.bark]) {
        if (o === undefined) continue;
        o.count = p.held.length;
        o.visible = p.held.length > 0;
    }
}
function put(t: Tree, want: number): void {
    if (t.lod === want) return;
    if (t.lod < 3) {
        // Fill the hole with the last tree so the drawn range stays packed.
        const old = pools[t.kind * 3 + t.lod], end = old.held.pop()!;
        if (end !== t) {
            old.held[t.slot] = end;
            end.slot = t.slot;
            write(old, t.slot, end);
        }
        resize(old);
        t.lod = 3;
    }
    if (want > 2) return;
    let level = want, p = pools[t.kind * 3 + level];
    while (p.held.length >= p.cap && level < 2) {
        level++;
        p = pools[t.kind * 3 + level];
    }
    t.lod = level;
    t.slot = p.held.length;
    p.held.push(t);
    write(p, t.slot, t);
    resize(p);
}

let lastFov = 0;
/** Call each frame; does nothing until the camera has moved a few metres or changed its lens. */
export function tendForest(eye: Vector3, fov: number): void {
    const from = farView.uFrom.value;
    if (eye.distanceTo(from) < 2.5 && Math.abs(fov - lastFov) < 2) return;
    from.copy(eye);
    lastFov = fov;
    const zoom = Math.max(0.35, fov / 40), last = farView.uReach.value, far = last / zoom + LAND;
    farView.uZoom.value = zoom;
    for (const plot of land) {
        const near = Math.hypot(plot.x - eye.x, plot.z - eye.z) < far;
        if (!near && !plot.live) continue;
        plot.live = false;
        for (const t of plot.trees) {
            const d = (Math.hypot(t.x - eye.x, t.y + 5 - eye.y, t.z - eye.z) * zoom) / kinds[t.kind].reach;
            // The outer limit is the one the pictures use; the inner two hold on a little, so nothing flickers between levels.
            const want = d >= last ? 3 : d < REACH[0] * (t.lod === 0 ? 1.06 : 1) ? 0 : d < REACH[1] * (t.lod <= 1 ? 1.06 : 1) ? 1 : 2;
            put(t, want);
            if (want < 3) plot.live = true;
        }
    }
}
console.log("trees", trees.length);

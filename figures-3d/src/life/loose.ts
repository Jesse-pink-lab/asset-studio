// The loose world: crates, barrels, sacks, tubs of fruit, pots and pails with bodies of their own weight. People walk into them, the player can lift,
// carry, throw and break them, split logs fall apart, spilt apples roll, and what is lighter than water floats off down the river.
import { InstancedMesh, Material, Matrix4, Mesh, Object3D, PerspectiveCamera, Quaternion, Vector3 } from "three";
import { assets, input, scene } from "clay";
import { ActiveEvents, Collider, ColliderDesc, QueryFilterFlags, Ray, RigidBody, RigidBodyDesc, TriMeshFlags, world } from "clay/physics";
import { assign, looks } from "../render/materials";
import { groundHeight, riverDistance, walkHeight } from "../world/height";
import { CHOP, site, stalls, WELL } from "../world/layout";
import { hash1 } from "../world/noise";
import { onFoot, walls } from "../camera";
import { trunks } from "../world/forest";
import { bulks, pushBeasts } from "./beasts";
import { chopper, moveOf, people } from "./folk";
import { stills } from "./goods";
import { made } from "./made";
import { soon } from "../start";
import { tall } from "./moves";
import { ground } from "./ways";

const models = assets.gltf("assets/models/loose.glb").scene;
type Spot = { x: number; y: number; z: number; turn: number; size: number };
const m4 = new Matrix4(), q4 = new Quaternion(), p3 = new Vector3(), s3 = new Vector3(), v3 = new Vector3();

/** What hits what this frame, for the ears: where, how hard (metres a second), and whether it was earthenware. */
export const knocks: { x: number; y: number; z: number; hard: number; clay: boolean; stuff: string }[] = [];

class Kind {
    readonly bodies: RigidBody[] = [];
    /** One body may have several shapes, so that a basket is hollow. */
    readonly colliders: Collider[][] = [];
    readonly sizes: number[] = [];
    readonly mass: number;
    /** Lighter than water? */
    readonly floats: boolean;
    private readonly sheets: InstancedMesh[] = [];
    private readonly own: Matrix4[] = [];
    private readonly rest: boolean[] = [];
    private readonly was: number[] = [];
    private readonly calm: number[] = [];
    private readonly bare: boolean[] = [];
    readonly gone: boolean[] = [];

    constructor(name: string, shape: (size: number) => ColliderDesc[], mass: number, spots: Spot[], floats: boolean, pool = false, breaks = 0, model = (): Object3D | undefined => models.getObjectByName(name), grip = 0.75, bounce = 0.12, readonly stuff = "wood", private readonly share: number[] = []) {
        this.mass = mass;
        this.floats = floats;
        soon(() => this.picture(name, model(), spots.length));
        soon(() => this.build(shape, spots, pool, breaks, grip, bounce));
    }
    private picture(name: string, group: Object3D | undefined, many: number): void {
        if (group === undefined) throw new Error("no loose " + name);
        group.updateMatrixWorld(true);
        const back = new Matrix4().copy(group.matrixWorld).invert();
        group.traverse((o: Object3D): void => {
            if (!(o instanceof Mesh)) return;
            const look = o.name.split("_")[0], mesh = new InstancedMesh(o.geometry, looks[look] ?? (o.material instanceof Material ? o.material : looks.timber), many);
            mesh.name = look;
            mesh.frustumCulled = false;
            mesh.visible = false;
            assign(mesh, { mirror: false });
            scene.add(mesh);
            this.sheets.push(mesh);
            this.own.push(new Matrix4().multiplyMatrices(back, o.matrixWorld));
        });
    }
    private build(shape: (size: number) => ColliderDesc[], spots: Spot[], pool: boolean, breaks: number, grip: number, bounce: number): void {
        const mass = this.mass;
        for (const a of spots) {
            const h = a.turn * 0.5, body = world.createRigidBody(RigidBodyDesc.dynamic().setTranslation(a.x, a.y, a.z).setRotation({ x: 0, y: Math.sin(h), z: 0, w: Math.cos(h) }).setLinearDamping(0.15).setAngularDamping(0.5));
            const parts = shape(a.size);
            this.colliders.push(parts.map((c, k) => {
                c.setMass(mass * a.size * a.size * a.size * (this.share.length === parts.length ? this.share[k] : 1 / parts.length)).setFriction(grip).setRestitution(bounce);
                if (breaks > 0) c.setActiveEvents(ActiveEvents.CONTACT_FORCE_EVENTS).setContactForceEventThreshold(breaks);
                return world.createCollider(c, body);
            }));
            this.bodies.push(body);
            this.sizes.push(a.size);
            this.rest.push(false);
            this.was.push(0);
            this.calm.push(0);
            this.bare.push(false);
            this.gone.push(pool);
            if (pool) body.setEnabled(false);
        }
        for (let i = 0; i < spots.length; i++) this.draw(i);
        for (const m of this.sheets) m.visible = true;
    }
    /** Without its filling (the leafy part). */
    empty(i: number): void { this.bare[i] = true; this.draw(i); }
    draw(i: number): void {
        const t = this.bodies[i].translation(), r = this.bodies[i].rotation(), k = this.gone[i] ? 0 : this.sizes[i];
        m4.compose(p3.set(t.x, t.y, t.z), q4.set(r.x, r.y, r.z, r.w), s3.set(k, k, k));
        for (let j = 0; j < this.sheets.length; j++) {
            const hide = this.bare[i] && this.sheets[j].name === "leafy";
            this.sheets[j].setMatrixAt(i, hide ? HIDDEN : place.multiplyMatrices(m4, this.own[j]));
        }
    }
    /** Moves the pictures of whatever is awake, floats it, and notes hard stops. */
    follow(dt: number): void {
        for (let i = 0; i < this.bodies.length; i++) {
            if (this.gone[i]) continue;
            const b = this.bodies[i], still = b.isSleeping();
            if (still && this.rest[i]) continue;
            this.rest[i] = still;
            this.draw(i);
            const v = b.linvel(), fast = Math.hypot(v.x, v.y, v.z), t = b.translation();
            if (this.was[i] - fast > 1.1 && this.mass > 0.05) knocks.push({ x: t.x, y: t.y, z: t.z, hard: Math.min(6, (this.was[i] - fast) * Math.min(1.5, 0.3 + this.mass * 0.06)), clay: false, stuff: this.stuff });
            this.was[i] = fast;
            // What has lain nearly still for a second is left alone until something touches it.
            const w = b.angvel();
            this.calm[i] = fast < 0.12 && Math.hypot(w.x, w.y, w.z) < 0.6 ? this.calm[i] + dt : 0;
            if (this.calm[i] > 1) { b.sleep(); this.calm[i] = 0; continue; }
            if (t.y < 0.15 && Math.abs(riverDistance(t.x, t.z)) < 14) {
                const wet = Math.min(1, Math.max(0, (0.12 - t.y) / 0.3)), m = this.mass * this.sizes[i] ** 3;
                if (this.floats) b.applyImpulse({ x: 0, y: m * 9.81 * 1.9 * wet * dt, z: 0 }, true);
                // The stream takes it along: towards the south, a little faster in the middle.
                b.applyImpulse({ x: -v.x * m * 1.6 * wet * dt, y: -v.y * m * 2.4 * wet * dt, z: (0.55 - v.z) * m * 1.6 * wet * dt }, true);
            }
        }
    }
    /** Takes the next one out of the pool. */
    private next = 0;
    spawn(x: number, y: number, z: number, vx: number, vy: number, vz: number, spin: number, turn = 0, as?: { x: number; y: number; z: number; w: number }): void {
        if (this.bodies.length === 0) return;
        const i = this.next, b = this.bodies[i], h = turn * 0.5;
        this.next = (this.next + 1) % this.bodies.length;
        this.gone[i] = false;
        this.rest[i] = false;
        this.was[i] = 0;
        b.setEnabled(true);
        b.setTranslation({ x, y, z }, true);
        b.setRotation(as ?? { x: 0, y: Math.sin(h), z: 0, w: Math.cos(h) }, true);
        b.setLinvel({ x: vx, y: vy, z: vz }, true);
        b.setAngvel({ x: spin * (Math.random() - 0.5), y: spin * (Math.random() - 0.5), z: spin * (Math.random() - 0.5) }, true);
    }
    lose(i: number): void {
        this.gone[i] = true;
        this.bodies[i].setEnabled(false);
        this.draw(i);
    }
}
const HIDDEN = new Matrix4().makeScale(0, 0, 0), place = new Matrix4();

// ---- What stands still ----------------------------------------------------------------------------------------------------------
const rock = world.createRigidBody(RigidBodyDesc.fixed());
soon(() => {
    // The ground of the village, a point every metre.
    const x0 = -50, x1 = 68, z0 = -52, z1 = 48, nx = x1 - x0 + 1, nz = z1 - z0 + 1, pos = new Float32Array(nx * nz * 3), idx = new Uint32Array((nx - 1) * (nz - 1) * 6);
    for (let j = 0; j < nz; j++) for (let i = 0; i < nx; i++) {
        const k = (j * nx + i) * 3;
        pos[k] = x0 + i;
        pos[k + 1] = walkHeight(x0 + i, z0 + j);
        pos[k + 2] = z0 + j;
    }
    let n = 0;
    for (let j = 0; j < nz - 1; j++) for (let i = 0; i < nx - 1; i++) {
        const a = j * nx + i;
        for (const k of [a, a + nx, a + 1, a + 1, a + nx, a + nx + 1]) idx[n++] = k;
    }
    ground.push(world.createCollider(ColliderDesc.trimesh(pos, idx, TriMeshFlags.FIX_INTERNAL_EDGES).setFriction(0.9), rock));
});
/** A block in the frame of a place: middle, half sizes. */
function block(px: number, py: number, pz: number, turn: number, x: number, y: number, z: number, hx: number, hy: number, hz: number): void {
    const c = Math.cos(turn), n = Math.sin(turn);
    world.createCollider(ColliderDesc.cuboid(hx, hy, hz).setTranslation(px + x * c + z * n, py + y, pz - x * n + z * c).setRotation({ x: 0, y: Math.sin(turn / 2), z: 0, w: Math.cos(turn / 2) }).setFriction(0.7), rock);
}
for (const w of walls) soon(() => {
    w.box.getCenter(p3);
    w.box.getSize(s3);
    w.mat.decompose(v3, q4, new Vector3());
    p3.y = 2;
    p3.applyMatrix4(w.mat);
    world.createCollider(ColliderDesc.cuboid(s3.x / 2, 3, s3.z / 2).setTranslation(p3.x, p3.y, p3.z).setRotation({ x: q4.x, y: q4.y, z: q4.z, w: q4.w }), rock);
});
soon(() => { for (const t of trunks) if (t[0] > -50 && t[0] < 68 && t[1] > -52 && t[1] < 48) world.createCollider(ColliderDesc.cylinder(3, Math.max(0.12, t[2])).setTranslation(t[0], walkHeight(t[0], t[1]) + 2.5, t[1]), rock); });
for (const s of stalls) {
    const y = walkHeight(s.x, s.z);
    block(s.x, y, s.z, s.ry, 0, 0.44, 0.41, 1.35, 0.44, 0.41);
    for (const a of [-1.45, 1.45]) for (const b of [-0.85, 0.85]) block(s.x, y, s.z, s.ry, a, 1.2, b, 0.05, 1.2, 0.05);
}
{
    const cx = 25.6, cz = -15.4, y = walkHeight(cx, cz);
    [1.27, 0.91, 0.55].forEach((h, k) => block(cx, y, cz, 0.3, 0, 0.1 + k * 0.23, 0, h, 0.115, h));
    block(cx, y, cz, 0.3, 0, 2, 0, 0.17, 2, 0.17);
    const wy = walkHeight(WELL.x, WELL.z);
    for (let i = 0; i < 12; i++) block(WELL.x, wy, WELL.z, (i / 12) * Math.PI * 2, 0, 0.38, 0.92, 0.27, 0.42, 0.17);
    for (const e of [-1.02, 1.02]) block(WELL.x, wy, WELL.z, WELL.ry, e, 1.2, 0, 0.09, 1.2, 0.09);
    block(CHOP.x, walkHeight(CHOP.x, CHOP.z), CHOP.z, 0.4, 0, 0.24, 0, 0.27, 0.25, 0.27);
    const inn = site("inn");
    for (const tx of [-3.9, 4.2]) {
        const c = Math.cos(inn.ry), n = Math.sin(inn.ry), px = inn.x + tx * c + 5.6 * n, pz = inn.z - tx * n + 5.6 * c, py = groundHeight(px, pz);
        block(px, py, pz, inn.ry + 0.08, 0, 0.74, 0, 1.05, 0.03, 0.43);
        for (const e of [-0.78, 0.78]) block(px, py, pz, inn.ry + 0.08, 0, 0.23, e, 1.0, 0.23, 0.15);
    }
}

soon(() => { for (const { name, spot: s } of stills) {
    // Factory things that always stand there: their own shape, but fixed.
    const m = made[name], c = Math.cos(s.turn), n = Math.sin(s.turn), k = s.size, turn = { x: 0, y: Math.sin(s.turn / 2), z: 0, w: Math.cos(s.turn / 2) }, x = s.x + (m.at[0] * c + m.at[2] * n) * k, z = s.z + (-m.at[0] * n + m.at[2] * c) * k;
    if (m.shape === "pieces") for (const p of m.pieces) world.createCollider(ColliderDesc.convexHull(new Float32Array(p.map((q) => q * k)))!.setTranslation(s.x, s.y, s.z).setRotation(turn).setFriction(0.7), rock);
    else world.createCollider((m.shape === "drum" ? ColliderDesc.cylinder(m.half[1] * k, m.half[0] * k) : m.shape === "ball" ? ColliderDesc.ball(m.half[0] * k) : ColliderDesc.cuboid(m.half[0] * k, m.half[1] * k, m.half[2] * k)).setTranslation(x, s.y + m.at[1] * k, z).setRotation(turn).setFriction(0.7), rock);
} });

// ---- What does not ---------------------------------------------------------------------------------------------------------------
const lists = new Map<string, Spot[]>();
/** Puts something down: on the ground, `up` metres higher if it stands on something else. */
function lay(name: string, x: number, z: number, half: number, turn = 0, size = 1, up = 0): void {
    const l = lists.get(name) ?? [];
    // Things from the factory stand on their own origin.
    l.push({ x, y: walkHeight(x, z) + (made[name] === undefined ? half * size : 0) + 0.015 + up, z, turn, size });
    lists.set(name, l);
}
function near(i: number, x: number, z: number): Vector3 {
    const s = stalls[i], c = Math.cos(s.ry), n = Math.sin(s.ry);
    return new Vector3(s.x + x * c + z * n, 0, s.z - x * n + z * c);
}
const roll = (k: number): number => hash1(k * 7.13 + 1.7);
const WARES = ["cookpot", "jug", "jar"], FRUIT = ["apples", "pears", "turnips"], ONE = ["apple", "pear", "turnip"];
/** Pots and full baskets: from the factory where it has them. */
const ware = (k: number): string => made[WARES[k]] === undefined ? "pot" + k : WARES[k];
const heap = (k: number): string => made[FRUIT[k % 3]] === undefined ? "tub" : FRUIT[k % 3];
for (let i = 0; i < stalls.length; i++) {
    let p = near(i, -2.02, -0.3);
    lay("sackful", p.x, p.z, 0.33, i * 1.3);
    p = near(i, -2.12, 0.38);
    if (i % 2 === 0) lay("sackful", p.x, p.z, 0.33, i, 0.93);
    p = near(i, 1.98, -0.45);
    lay("barrel", p.x, p.z, 0.39, i);
    p = near(i, 0.2, -1.3);
    lay("crate", p.x, p.z, 0.21, stalls[i].ry + 0.2);
}
// Fruit stall: tubs in front. Pot stall: wares on the counter and on the ground.
let g = near(0, -1.0, 1.42);
lay(heap(0), g.x, g.z, 0.165, 0.4, 1.08);
g = near(0, 0.95, 1.46);
lay("crate", g.x, g.z, 0.21, stalls[0].ry + 0.15);
for (let i = 0; i < 12; i++) {
    g = near(3, -1.1 + (i % 6) * 0.42 + 0.05 * roll(i), 0.24 + Math.floor(i / 6) * 0.31);
    const k = Math.floor(roll(i + 30) * 2.99), h = [0.26, 0.34, 0.44][k] / 2;
    lay(ware(k), g.x, g.z, h, roll(i) * 6, 0.92, 0.885 - 0.015 + walkHeight(stalls[3].x, stalls[3].z) - walkHeight(g.x, g.z));
}
// Room is left where the customer stands.
for (let i = 0; i < 6; i++) {
    g = near(3, [-1.34, -1.0, 0.28, 0.62, 0.97, 1.32][i], 1.26 + 0.2 * roll(i + 9));
    const k = 1 + (i % 2);
    lay(ware(k), g.x, g.z, [0.26, 0.34, 0.44][k] / 2, i, 1.0 + 0.12 * roll(i + 4));
}
for (const [x, z, t, u] of [[27.6, -12.4, 0.4, 0], [28.45, -12.1, 0.1, 0], [27.95, -12.3, 0.7, 0.44], [20.6, -25.0, 1.1, 0], [-24.2, -4.4, 0.3, 0], [36.2, -7.2, 0.5, 0], [37.12, -7.6, 1.2, 0]] as number[][]) lay("crate", x, z, 0.21, t, 1, u);
[[19.5, -24.4], [20.1, -24.7], [27.6, 12.2]].forEach((p, i) => lay(heap(i), p[0], p[1], 0.165, p[0]));
for (const [x, z, u] of [[26.8, -10.2, 0], [27.35, -10.15, 0], [27.9, -10.25, 0], [27.1, -9.7, 0], [-24.05, 3.1, 0], [-24.6, 3.42, 0]] as number[][]) lay("sackful", x, z, 0.33, x * 2, 1, u);
for (const [x, z] of [[30.6, -27.6], [31.3, -27.4], [-24.05, 1.95], [22.9, -18.0], [33.2, 8.4]] as number[][]) lay("barrel", x, z, 0.39, x);
for (const [x, z] of [[19.9, -17.6], [22.5, -20.6], [11.9, 7.4], [35.4, 6.6], [63.0, 12.2]] as number[][]) lay("pail", x, z, 0.15, x);
for (const [x, z] of [[22.9, -12.2], [26.1, -11.9], [-30.75, 4.6]] as number[][]) lay("stump", x, z, 0.17, x);
lay("ball", 18.6, -16.9, 0.105);
// Blocks under the broken cart, tools of the wheelwright beside it.
{
    const s = site("smithy"), c = Math.cos(s.ry), n = Math.sin(s.ry), t = s.ry + 0.35, x = s.x + 6.3 * c + 2.0 * n, z = s.z - 6.3 * n + 2.0 * c;
    lay("stump", x - 0.62 * Math.cos(t), z + 0.62 * Math.sin(t), 0.17, 1);
    lay("pail", x - 1.7 * Math.cos(t) - 0.5 * Math.sin(t), z + 1.7 * Math.sin(t) - 0.5 * Math.cos(t), 0.15, 2);
}
lay("plank", 33.0, 9.6, 0.02, 0.6);
lay("plank", 33.1, 9.7, 0.02, 0.75, 1, 0.04);
// ---- What the factory adds: something to read in every yard ------------------------------------------------------------------
/** A place in a house's own frame, front towards +z. */
function yard(id: string, x: number, z: number): Vector3 { const s = site(id), c = Math.cos(s.ry), n = Math.sin(s.ry); return new Vector3(s.x + x * c + z * n, 0, s.z - x * n + z * c); }
function set(name: string, p: Vector3, turn = 0, up = 0, size = 1): void { if (made[name] !== undefined) lay(name, p.x, p.z, 0, turn, size, up); }
/** Something under it to stand on: a stump, a plank over two stumps, a table. */
const STUMP = 0.34, TABLE = 0.77;
{
    // Beside the gardener's cottage the dairywoman churns; whey pot, pails, a cheese and her stool are at hand.
    const d = (x: number, z: number): Vector3 => new Vector3(29.45 + x, 0, 17.7 + z);
    set("cauldron", d(0.55, 1.75), 0.5);
    set("stool", d(1.05, 1.1), 1.2);
    lay("pail", 29.3, 16.55, 0.15, 0.4);
    lay("stump", 29.2, 18.95, 0.17, 0.3);
    set("cheese", new Vector3(29.2, 0, 18.95), 2.2, STUMP + 0.02);
    // The inn sets a table: jug and loaf on one, cheese and ham on the other, a lantern by the door.
    const t = (x: number, dx: number, dz: number): Vector3 => yard("inn", x + dx, 5.6 + dz);
    set("jug", t(-3.9, 0.62, 0.05), 0.7, TABLE);
    set("bread", t(-3.9, -0.66, -0.05), 0.2, TABLE);
    set("cheese", t(4.2, -0.68, 0.02), 2.6, TABLE);
    set("jug", t(4.2, 0.66, 0.08), 2.4, TABLE, 0.94);
    set("ham", t(4.2, 0.30, -0.16), 1.9, TABLE);
    // The smith's customers leave their things.
    set("saddle", new Vector3(33.2, 0, 8.4), 0.6, 0.8);
    // The cloth merchant's chest, the punishment for false weights at the edge of the square.
    set("chest", near(1, 0.62, 1.52), stalls[1].ry + 0.12);
    set("clothpile", near(1, 1.62, 1.42), stalls[1].ry + 0.3);
    set("stocks", new Vector3(18.4, 0, -11.2), 0.95);
    set("hencrate", new Vector3(26.2, 0, -12.9), 0.5);
    // Spinning in the last sun beside the mill cottage, bees behind the garden.
    set("wheel_spinning", yard("millcottage", 3.0, 4.1), 0.42 + 0.3);
    set("stool", yard("millcottage", 3.5, 4.9), 0.4);
    for (let i = 0; i < 4; i++) set("skep", new Vector3(-43.8 + i * 0.95, 0, -7.6 - i * 0.12), 0.2 + roll(i + 60) * 0.5, 0, 0.94 + 0.1 * roll(i + 61));
    // Boots drying on the ferryman's doorstep.
    set("shoes", yard("cottageD", 2.5, 4.1), 0.6);
    set("lantern", yard("inn", -2.1, 4.12), 0.3, 0.48);
    set("birdcage", yard("inn", -1.35, 4.12), 0.35, 0.48);
    // The gardener's barrow at the end of the rows.
    set("wheelbarrow", new Vector3(19.6, 0, 24.2), 0.9);
}
const spare = (n: number): Spot[] => { const l: Spot[] = []; for (let i = 0; i < n; i++) l.push({ x: 0, y: -30 - i, z: 0, turn: 0, size: 1 }); return l; };
const all: Kind[] = [], names = new Map<string, Kind>();
function kind(name: string, shape: (k: number) => ColliderDesc, mass: number, floats: boolean, pool = 0, breaks = 0): Kind {
    const mine = pool > 0 ? spare(pool) : made[name] === undefined ? lists.get(name) ?? [] : [];
    const k = new Kind(name, (q) => [shape(q)], mass, mine, floats, pool > 0, breaks, () => models.getObjectByName(name), 0.75, name === "ball" ? 0.55 : 0.12, breaks > 0 ? "crock" : name === "sackful" ? "soft" : "wood");
    all.push(k);
    if (mine.length > 0) names.set(name, k);
    return k;
}
kind("crate", (k) => ColliderDesc.cuboid(0.37 * k, 0.21 * k, 0.27 * k), 9, true);
kind("barrel", (k) => ColliderDesc.cylinder(0.39 * k, 0.265 * k), 34, true);
kind("sackful", (k) => ColliderDesc.cylinder(0.32 * k, 0.225 * k), 38, false);
const tubs = kind("tub", (k) => ColliderDesc.cylinder(0.165 * k, 0.25 * k), 14, true);
const pots = [0, 1, 2].map((i) => kind("pot" + i, (k) => ColliderDesc.cylinder([0.13, 0.17, 0.22][i] * k, [0.085, 0.11, 0.135][i] * k), [1.2, 2.1, 3.6][i], false, 0, [190, 260, 380][i]));
kind("pail", (k) => ColliderDesc.cylinder(0.15 * k, 0.145 * k), 2.4, true);
kind("stump", (k) => ColliderDesc.cylinder(0.17 * k, 0.17 * k), 15, true);
kind("ball", (k) => ColliderDesc.ball(0.105 * k), 0.45, true);
kind("plank", (k) => ColliderDesc.cuboid(0.55 * k, 0.015 * k, 0.135 * k), 4, true);
const apples = kind("apple", (k) => ColliderDesc.ball(0.033 * k), 0.13, true, 48);
const halves = kind("halflog", (k) => ColliderDesc.cuboid(0.045 * k, 0.152 * k, 0.0225 * k), 1.1, true, 8);
const shards = kind("shard", (k) => ColliderDesc.cuboid(0.04 * k, 0.008 * k, 0.03 * k), 0.09, false, 40);
const crocks: Kind[] = [...pots];
/** Whatever the factory made brings its own shape, weight and temper (src/life/made.ts). */
function bring(name: string, spots: Spot[], pool = false): Kind | undefined {
    const m = made[name];
    if (m === undefined) return undefined;
    const at = m.at, h = m.half, shape = (k: number): ColliderDesc[] => {
        if (m.shape === "pieces") return m.pieces.map((p): ColliderDesc => ColliderDesc.convexHull(new Float32Array(p.map((q) => q * k)))!);
        const c = m.shape === "drum" ? ColliderDesc.cylinder(h[1] * k, h[0] * k) : m.shape === "ball" ? ColliderDesc.ball(h[0] * k) : ColliderDesc.cuboid(h[0] * k, h[1] * k, h[2] * k);
        return [c.setTranslation(at[0] * k, at[1] * k, at[2] * k)];
    };
    const k = new Kind(name, shape, m.weight, spots, m.floats, pool, m.breaks, () => m.model.scene, m.grip, m.bounce, m.sound, m.shape === "pieces" ? m.share : []);
    all.push(k);
    names.set(name, k);
    if (m.breaks > 0) crocks.push(k);
    return k;
}
for (const [name, spots] of lists) bring(name, spots);
const heaps = FRUIT.map((n): Kind | undefined => names.get(n)), singles = ONE.map((n): Kind | undefined => bring(n, spare(32), true)), bare = bring("emptybasket", spare(8), true);

// ---- People are solid too ----------------------------------------------------------------------------------------------------------
type Shape = { body: RigidBody; x: number; z: number };
const crowd: Shape[] = people.map((a) => {
    const small = tall[a.kind] ?? 1, body = world.createRigidBody(RigidBodyDesc.kinematicPositionBased().setTranslation(a.x, a.root.position.y + 0.85 * small, a.z));
    world.createCollider(ColliderDesc.capsule(0.55 * small, 0.21 * small).setFriction(0.3), body);
    return { body, x: a.x, z: a.z };
});
const me = world.createRigidBody(RigidBodyDesc.kinematicPositionBased().setTranslation(0, -60, 0));
world.createCollider(ColliderDesc.capsule(0.55, 0.27).setFriction(0.3), me);

// ---- Hands of the player -------------------------------------------------------------------------------------------------------------
let held: RigidBody | undefined, weight = 1, split = 0;
const goal = new Vector3(), ahead = new Vector3();
/** On foot: a click picks up what is under the eye or puts it down again, the right button throws it. */
export function reach(camera: PerspectiveCamera): void {
    if (!onFoot()) { held = undefined; return; }
    // Nobody lets you walk through them.
    for (const a of people) {
        if (a.hidden) continue;
        const dx = camera.position.x - a.x, dz = camera.position.z - a.z, d = Math.hypot(dx, dz);
        if (d < 0.55 && d > 1e-4 && Math.abs(camera.position.y - 1.6 - a.root.position.y) < 1.2) {
            camera.position.x += (dx / d) * (0.55 - d);
            camera.position.z += (dz / d) * (0.55 - d);
        }
    }
    for (const b of bulks) {
        const a = b.actor, dx = camera.position.x - a.x, dz = camera.position.z - a.z, d = Math.hypot(dx, dz), keep = b.radius + 0.28;
        if (b.high < 0.35 || d > keep || d < 1e-4 || Math.abs(camera.position.y - 1.6 - a.root.position.y) > 1.2) continue;
        camera.position.x += (dx / d) * (keep - d);
        camera.position.z += (dz / d) * (keep - d);
    }
    camera.getWorldDirection(ahead);
    if (input.pointer.justPressed(0) && input.pointer.locked) {
        if (held !== undefined) held = undefined;
        else {
            const hit = world.castRay(new Ray(camera.position.clone(), ahead.clone()), 2.7, true, QueryFilterFlags.ONLY_DYNAMIC), body = hit?.collider.parent();
            if (body !== undefined && body !== null) { held = body; weight = Math.max(0.1, body.mass()); }
        }
    }
    if (input.pointer.justPressed(2) && held !== undefined) {
        // A strong arm gives a light thing 11 m/s and a barrel barely 2.
        const v = Math.min(11, 75 / (weight + 5));
        held.setLinvel({ x: ahead.x * v, y: ahead.y * v + 1.2, z: ahead.z * v }, true);
        held = undefined;
    }
}
export function pushThings(dt: number, camera: PerspectiveCamera): void {
    for (let i = 0; i < people.length; i++) {
        const a = people[i], c = crowd[i], here = !a.hidden;
        if (c.body.isEnabled() !== here) c.body.setEnabled(here);
        if (here && (Math.abs(a.x - c.x) > 1e-3 || Math.abs(a.z - c.z) > 1e-3)) {
            c.x = a.x;
            c.z = a.z;
            c.body.setNextKinematicTranslation({ x: a.x, y: a.root.position.y + 0.85, z: a.z });
        }
    }
    pushBeasts();
    const walks = onFoot();
    me.setNextKinematicTranslation(walks ? { x: camera.position.x, y: camera.position.y - 0.83, z: camera.position.z } : { x: 0, y: -60, z: 0 });
    if (held !== undefined) {
        // Carried by pulling it to a place in front of the chest: what is heavy lags, sags and may only be dragged.
        const t = held.translation(), arms = 1 / (1 + Math.max(0, weight - 12) / 9);
        camera.getWorldDirection(ahead);
        goal.copy(camera.position).addScaledVector(ahead, 1.25);
        goal.y -= 0.18 + (1 - arms) * 0.5;
        const k = 11 * arms, vx = (goal.x - t.x) * k, vy = (goal.y - t.y) * k, vz = (goal.z - t.z) * k, v = Math.hypot(vx, vy, vz), cap = Math.min(1, 6.5 * arms / (v + 1e-6)), was = held.linvel();
        held.setLinvel({ x: vx * cap, y: weight > 45 ? was.y : vy * cap, z: vz * cap }, true);
        const w = held.angvel();
        held.setAngvel({ x: w.x * 0.86, y: w.y * 0.86, z: w.z * 0.86 }, true);
        if (Math.hypot(goal.x - t.x, goal.y - t.y, goal.z - t.z) > 2.4) held = undefined;
    }
    void dt;
}

function smash(k: Kind, i: number): void {
    const t = k.bodies[i].translation(), v = k.bodies[i].linvel();
    if (held === k.bodies[i]) held = undefined;
    k.lose(i);
    for (let n = 0; n < 7; n++) shards.spawn(t.x + (Math.random() - 0.5) * 0.12, t.y + (Math.random() - 0.3) * 0.12, t.z + (Math.random() - 0.5) * 0.12, v.x * 0.4 + (Math.random() - 0.5) * 2.6, 0.6 + Math.random() * 1.8, v.z * 0.4 + (Math.random() - 0.5) * 2.6, 24, Math.random() * 6);
    knocks.push({ x: t.x, y: t.y, z: t.z, hard: 5, clay: true, stuff: "crock" });
}
const tipped = new Set<number>();
export function followThings(dt: number): void {
    knocks.length = 0;
    world.drainContactForceEvents((e) => {
        for (const k of crocks) for (let i = 0; i < k.colliders.length; i++) if (!k.gone[i] && k.colliders[i].some((c) => e.collider1() === c || e.collider2() === c)) smash(k, i);
    });
    // A tub on its side loses its apples.
    for (let i = 0; i < tubs.bodies.length; i++) {
        if (tipped.has(i) || tubs.bodies[i].isSleeping()) continue;
        const r = tubs.bodies[i].rotation();
        v3.set(0, 1, 0).applyQuaternion(q4.set(r.x, r.y, r.z, r.w));
        if (v3.y < 0.45) {
            const t = tubs.bodies[i].translation(), v = tubs.bodies[i].linvel();
            tipped.add(i);
            tubs.empty(i);
            for (let n = 0; n < 16; n++) apples.spawn(t.x + v3.x * (0.2 + 0.08 * (n % 4)) + (Math.random() - 0.5) * 0.2, t.y + v3.y * 0.2 + 0.05 + 0.05 * Math.floor(n / 6), t.z + v3.z * (0.2 + 0.08 * (n % 4)) + (Math.random() - 0.5) * 0.2, v.x + v3.x * 1.4 + (Math.random() - 0.5) * 0.6, 0.3, v.z + v3.z * 1.4 + (Math.random() - 0.5) * 0.6, 8);
        }
    }
    // The same for baskets from the factory: an empty one takes the place of the full one.
    for (let j = 0; j < heaps.length; j++) {
        const k = heaps[j];
        if (k === undefined || bare === undefined) continue;
        for (let i = 0; i < k.bodies.length; i++) {
            if (k.gone[i] || k.bodies[i].isSleeping()) continue;
            const r = k.bodies[i].rotation(), t = k.bodies[i].translation(), v = k.bodies[i].linvel();
            v3.set(0, 1, 0).applyQuaternion(q4.set(r.x, r.y, r.z, r.w));
            if (v3.y > 0.5) continue;
            if (held === k.bodies[i]) held = undefined;
            k.lose(i);
            bare.spawn(t.x, t.y, t.z, v.x, v.y, v.z, 0, 0, r);
            for (let n = 0; n < 14; n++) (singles[j] ?? apples).spawn(t.x + v3.x * (0.3 + 0.07 * (n % 4)) + (Math.random() - 0.5) * 0.24, t.y + v3.y * 0.3 + 0.06 + 0.06 * Math.floor(n / 5), t.z + v3.z * (0.3 + 0.07 * (n % 4)) + (Math.random() - 0.5) * 0.24, v.x + v3.x * 1.3 + (Math.random() - 0.5) * 0.6, 0.3, v.z + v3.z * 1.3 + (Math.random() - 0.5) * 0.6, 8);
        }
    }
    // The axe goes through: two halves jump apart.
    const chop = moveOf("carter", "chop"), now = chopper.clock();
    if (chop.hits.length > 0 && chopper.current === "chop" && !chopper.hidden) {
        // What was one log a moment ago is not drawn while the next one takes its place among those that wait.
        const log = chopper.held("chop", 1);
        if (log !== undefined) log.visible = !chop.hits.some((at) => now >= at - 0.03 && now < at + 0.06);
        for (const at of chop.hits) if (split < at - 0.03 && now >= at - 0.03 && now < at + 0.3) {
            const y = walkHeight(CHOP.x, CHOP.z) + 0.665;
            for (const e of [-1, 1]) halves.spawn(CHOP.x + e * 0.02, y, CHOP.z, e * (1.5 + Math.random() * 0.8), 1.0 + Math.random() * 0.5, (Math.random() - 0.5) * 0.7, 9, -e * Math.PI / 2);
        }
        split = now;
    }
    for (const k of all) k.follow(dt);
}
/** For tests: a look into the loose world, and hands without a mouse. */
export const probe = {
    count: (): number => all.reduce((n, k) => n + k.gone.filter((g) => !g).length, 0),
    asleep: (): number => all.reduce((n, k) => n + k.bodies.filter((b, i) => !k.gone[i] && b.isSleeping()).length, 0),
    lowest: (): number => all.reduce((n, k) => k.bodies.reduce((o, b, i) => (k.gone[i] ? o : Math.min(o, b.translation().y)), n), 9),
    first: (name: string): RigidBody | undefined => names.get(name)?.bodies[0],
    find: (name: string, x: number, z: number): RigidBody | undefined => {
        let best: RigidBody | undefined, d = 1e9;
        for (const b of names.get(name)?.bodies ?? []) { const t = b.translation(), q = Math.hypot(t.x - x, t.z - z) - t.y * 0.2; if (q < d) { d = q; best = b; } }
        return best;
    },
    /** What starts out inside something else. */
    clashes: (): string[] => {
        const out: string[] = [], seen: string[] = [];
        const who = (c: Collider): string => {
            const p = c.parent(), q = c.translation(), at = `at ${q.x.toFixed(2)}, ${q.y.toFixed(2)}, ${q.z.toFixed(2)}`, w = crowd.findIndex((k) => k.body === p);
            if (w >= 0) return `person ${people[w].kind} ${at}`;
            const beast = bulks.find((k) => k.body === p);
            if (beast !== undefined) return `beast ${beast.actor.kind} ${at}`;
            for (const [name, k] of names) if (k.colliders.some((q) => q.includes(c))) return `${name} ${at}`;
            return `still thing ${at}`;
        };
        for (const k of all) k.colliders.forEach((l, i) => { for (const c of l) {
            if (k.gone[i]) continue;
            world.contactPairsWith(c, (o) => {
                let deep = 0;
                world.contactPair(c, o, (m) => { for (let n = 0; n < m.numContacts(); n++) deep = Math.min(deep, m.contactDist(n) ?? 0); });
                const text = [who(c), who(o)].sort().join(" and ");
                if (deep < -0.004 && !seen.includes(text)) { seen.push(text); out.push(`${(-deep * 100).toFixed(1)} cm: ${text}`); }
            });
        } });
        return out;
    },
    /** Whatever is still moving, and what it touches. */
    restless: (): string[] => {
        const out: string[] = [];
        for (const [name, k] of names) k.bodies.forEach((b, i) => {
            if (k.gone[i] || b.isSleeping()) return;
            const t = b.translation(), v = b.linvel(), near_: string[] = [];
            for (const own of k.colliders[i]) world.contactPairsWith(own, (c) => { const p = c.parent(), q = c.translation(); near_.push(p === rock ? `still thing at ${q.x.toFixed(1)}, ${q.y.toFixed(1)}, ${q.z.toFixed(1)}` : crowd.some((w) => w.body === p) ? `person ${people[crowd.findIndex((w) => w.body === p)].kind}` : "loose thing"); });
            out.push(`${name} at ${t.x.toFixed(2)}, ${t.y.toFixed(2)}, ${t.z.toFixed(2)} speed ${Math.hypot(v.x, v.y, v.z).toFixed(3)} touches ${near_.join("; ")}`);
        });
        return out;
    },
    broken: (): number => crocks.reduce((n, k) => n + k.gone.filter((g) => g).length, 0),
    take: (b: RigidBody): void => { held = b; weight = Math.max(0.1, b.mass()); },
    hurl: (camera: PerspectiveCamera): void => {
        if (held === undefined) return;
        const v = Math.min(11, 75 / (weight + 5));
        camera.getWorldDirection(ahead);
        held.setLinvel({ x: ahead.x * v, y: ahead.y * v + 1.2, z: ahead.z * v }, true);
        held = undefined;
    },
};

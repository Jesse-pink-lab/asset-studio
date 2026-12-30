// Livestock, poultry, waterfowl and the horse with its cart.
import { AnimationClip, CylinderGeometry, Euler, Group, Mesh, MeshStandardMaterial, Object3D, Quaternion, Vector3 } from "three";
import { assets, scene } from "clay";
import { ColliderDesc, RigidBody, RigidBodyDesc, world } from "clay/physics";
import { clock } from "../day";
import { dress } from "../render/materials";
import { riverDistance, riverHalf, walkHeight } from "../world/height";
import { BRIDGE } from "../world/layout";
import { hash1 } from "../world/noise";
import { rings } from "../world/water";
import { Actor } from "./actor";
import { blockers, bridge, folkKind, moveOf, people, shepherd } from "./folk";
import { gaits } from "./gaits";
import { tool } from "./gear";
import { Hanging } from "./hanging";
import { made } from "./made";
import { soon } from "../start";
import { clear, room } from "./ways";

type Kind = { scene: Object3D; animations: AnimationClip[] };
const kinds: Record<string, Kind> = {
    horse: assets.gltf("assets/models/beasts/horse.glb"), cow: assets.gltf("assets/models/beasts/cow.glb"), sheep: assets.gltf("assets/models/beasts/sheep.glb"), pig: assets.gltf("assets/models/beasts/pig.glb"),
    dog: assets.gltf("assets/models/beasts/dog.glb"), hen: assets.gltf("assets/models/beasts/hen.glb"), cock: assets.gltf("assets/models/beasts/cock.glb"), goose: assets.gltf("assets/models/beasts/goose.glb"), duck: assets.gltf("assets/models/beasts/duck.glb"),
    goat: assets.gltf("assets/models/beasts/goat.glb"), cat: assets.gltf("assets/models/beasts/cat.glb"), donkey: assets.gltf("assets/models/beasts/donkey.glb"),
};
const all: Actor[] = [];
let count = 0;
const roll = (k: number): number => hash1(count * 7.31 + k * 3.17);

function make(kind: string, size: number): Actor {
    const k = kinds[kind], g = gaits[kind], a = new Actor(k.scene, k.animations, g.walk * size, g.middle, g.reach, g.sight);
    if (g.trot > 0) a.setPace("trot", g.trot * size);
    a.root.scale.setScalar(size);
    a.kind = kind;
    all.push(a);
    count++;
    return a;
}

/** Trunks of the animals: half the length, radius and height of the middle, metres. They are solid like people. */
const trunk: Record<string, number[]> = {
    horse: [0.62, 0.33, 1.12], cow: [0.6, 0.36, 0.92], sheep: [0.26, 0.24, 0.48], goat: [0.26, 0.18, 0.5], donkey: [0.42, 0.22, 0.78], pig: [0.32, 0.24, 0.4], dog: [0.22, 0.13, 0.42], cat: [0.13, 0.08, 0.17], hen: [0.05, 0.11, 0.2], cock: [0.06, 0.12, 0.24], goose: [0.1, 0.15, 0.32],
};
export type Bulk = { actor: Actor; body: RigidBody; high: number; radius: number };
export const bulks: Bulk[] = [];
const onItsSide = new Quaternion().setFromAxisAngle(new Vector3(1, 0, 0), Math.PI / 2), facing = new Quaternion(), upright = new Vector3(0, 1, 0);
function solid(a: Actor): Bulk {
    const t = trunk[a.kind], k = a.root.scale.x, body = world.createRigidBody(RigidBodyDesc.kinematicPositionBased().setTranslation(a.x, a.root.position.y + t[2] * k, a.z)), trunk_ = ColliderDesc.capsule(t[0] * k, t[1] * k).setRotation(onItsSide).setFriction(0.3);
    // A hen finds its way round things, but it does not shove a crate across the square.
    world.createCollider(t[2] < 0.36 ? trunk_.setCollisionGroups(0x00020000) : trunk_, body);
    const b = { actor: a, body, high: t[2] * k, radius: (t[0] * 0.5 + t[1]) * k };
    bulks.push(b);
    return b;
}
/** Moves the solid part along; called with the physics. */
export function pushBeasts(): void {
    for (const b of bulks) {
        const a = b.actor, p = b.body.translation(), y = a.root.position.y + b.high;
        facing.setFromAxisAngle(upright, a.heading);
        const r = b.body.rotation();
        if (Math.abs(p.x - a.x) + Math.abs(p.y - y) + Math.abs(p.z - a.z) < 1e-3 && Math.abs(r.x * facing.x + r.y * facing.y + r.z * facing.z + r.w * facing.w) > 0.99999) continue;
        b.body.setNextKinematicTranslation({ x: a.x, y, z: a.z });
        b.body.setNextKinematicRotation({ x: facing.x, y: facing.y, z: facing.z, w: facing.w });
    }
}

/** Whoever an animal steps aside for: people, the player, and the dog. */
const threats: { x: number; z: number; moves: boolean; dog: boolean }[] = [];
/** Grazes, wanders a little, looks up; keeps inside its pasture, off its neighbours, round whatever stands about, and out of people's way. */
class Grazer {
    readonly actor: Actor;
    private readonly home: number[];
    private readonly mates: Grazer[];
    private readonly feed: string;
    private readonly bulk: Bulk;
    /** Half its width, for finding a way. */
    private readonly half: number;
    private wait: number;
    private look = Math.random() * 0.3;
    private goal: number[] | undefined;
    private tries = 0;
    private seed: number;
    constructor(kind: string, home: number[], mates: Grazer[], size: number, feed: string) {
        this.actor = make(kind, size);
        this.home = home;
        this.mates = mates;
        this.feed = feed;
        this.seed = count * 13.7;
        this.half = (trunk[kind][1] + 0.05) * size;
        const a = roll(1) * 6.283, r = Math.sqrt(roll(2)) * home[2];
        this.actor.stand(home[0] + Math.cos(a) * r, home[1] + Math.sin(a) * r, roll(3) * 6.283);
        this.actor.play(feed, 0, roll(4) * 2);
        this.wait = 2 + roll(5) * 12;
        this.bulk = solid(this.actor);
        this.bulk.body.setEnabled(false);
        mates.push(this);
        // Once everything stands where it belongs: nobody starts inside a pail.
        soon(() => soon(() => this.settle()));
    }
    private settle(): void {
        const reach = this.half + 0.5 * trunk[this.actor.kind][0];
        for (let k = 0; k < 24 && !room(this.actor.x, this.actor.z, reach, this.bulk.body); k++) {
            const a = this.next() * 6.283, r = Math.sqrt(this.next()) * this.home[2];
            this.actor.stand(this.home[0] + Math.cos(a) * r, this.home[1] + Math.sin(a) * r, this.next() * 6.283);
        }
        // Solid only from here on: a body that starts inside a crate would hurl it away.
        this.bulk.body.setTranslation({ x: this.actor.x, y: this.actor.root.position.y + this.bulk.high, z: this.actor.z }, true);
        this.bulk.body.setEnabled(true);
        slope(this.actor, 0.4);
    }
    private next(): number { return hash1(this.seed += 1.37); }
    /** Sets off if there is a free way of some length in about this direction. */
    private head(t: number, r: number, hurry: number): boolean {
        const a = this.actor;
        let x = a.x + Math.cos(t) * r, z = a.z + Math.sin(t) * r;
        const d = Math.hypot(x - this.home[0], z - this.home[1]), most = this.home[2] * (hurry > 1 ? 1.35 : 1);
        if (d > most) {
            x = this.home[0] + ((x - this.home[0]) / d) * most * 0.85;
            z = this.home[1] + ((z - this.home[1]) / d) * most * 0.85;
        }
        const long = Math.hypot(x - a.x, z - a.z), share = clear(a.x, a.z, x, z, this.half, this.bulk.body), go = share * long - (share < 1 ? 0.12 + trunk[a.kind][0] : 0);
        if (go < (hurry > 1 ? 0.35 : 0.7)) return false;
        this.goal = [a.x + ((x - a.x) / long) * go, a.z + ((z - a.z) / long) * go];
        this.wait = 0;
        a.speed = a.pace * hurry;
        a.play("walk", hurry > 1 ? 0.2 : 0.5);
        return true;
    }
    private stop(): void {
        this.goal = undefined;
        // Moves on at once if it has come to stand in a neighbour, unless it is so crowded that nothing better is to be had.
        const free = room(this.actor.x, this.actor.z, this.half + 0.5 * trunk[this.actor.kind][0], this.bulk.body);
        this.tries = free ? 0 : this.tries + 1;
        this.wait = free || this.tries > 6 ? 5 + this.next() * 16 : 0.2;
        this.actor.play(this.next() < 0.78 ? this.feed : "idle", 0.6);
    }
    /** Out of the way of whoever comes too close. */
    private dodge(): void {
        const a = this.actor, small = trunk[a.kind][2] < 0.35, near = small ? 0.95 : 0.7 + trunk[a.kind][0] + trunk[a.kind][1];
        for (const q of threats) {
            const dx = a.x - q.x, dz = a.z - q.z, d = Math.hypot(dx, dz), keep = q.dog ? (a.kind === "sheep" ? 2.4 : 1.2) : q.moves ? near : near * 0.55;
            if (d > keep || d < 1e-3) continue;
            if (this.goal !== undefined && (this.goal[0] - a.x) * dx + (this.goal[1] - a.z) * dz > 0) { a.speed = Math.max(a.speed, a.pace * (small ? 2.4 : 1.6)); return; }
            const t = Math.atan2(dz, dx);
            for (const turn of [0, 0.7, -0.7, 1.3, -1.3]) if (this.head(t + turn + (this.next() - 0.5) * 0.4, 1.1 + this.next() * 1.1, small ? 2.4 : 1.6)) return;
            return;
        }
    }
    move(dt: number): void {
        const a = this.actor;
        this.look -= dt;
        if (this.look < 0) {
            this.look = 0.25 + 0.1 * this.next();
            this.dodge();
            // Something has come into the way since it set off.
            if (this.goal !== undefined) {
                const dx = this.goal[0] - a.x, dz = this.goal[1] - a.z, d = Math.hypot(dx, dz), far = Math.min(d, 0.35 + trunk[a.kind][0]);
                if (d > 0.4 && clear(a.x, a.z, a.x + (dx / d) * far, a.z + (dz / d) * far, this.half, this.bulk.body) < 0.7) this.stop();
            }
        }
        if (this.goal !== undefined) {
            let px = 0, pz = 0;
            for (const m of this.mates) {
                if (m === this) continue;
                const dx = a.x - m.actor.x, dz = a.z - m.actor.z, d = Math.hypot(dx, dz), keep = 0.45 + 2 * this.bulk.radius;
                if (d < keep && d > 0.01) {
                    px += (dx / d) * (keep - d) * 2.2;
                    pz += (dz / d) * (keep - d) * 2.2;
                }
            }
            this.wait -= dt;
            if (a.toward(this.goal[0] + px, this.goal[1] + pz, dt, 0.2 + this.bulk.radius * 0.35) || this.wait < -9) this.stop();
            slope(a, 0.45);
            return;
        }
        a.coast(dt);
        this.wait -= dt;
        if (this.wait > 0) return;
        for (let k = 0; k < 6; k++) if (this.head(this.next() * 6.283, 1.4 + this.next() * 2.6, 1)) return;
        this.wait = 3;
    }
}
const tilt = new Euler();
tilt.order = "YXZ";
/** Leans a four-legged animal into the slope it stands on. */
function slope(a: Actor, half: number): void {
    const s = Math.sin(a.heading) * half, c = Math.cos(a.heading) * half;
    tilt.set(-Math.atan2(walkHeight(a.x + s, a.z + c) - walkHeight(a.x - s, a.z - c), half * 2), a.heading, 0);
    a.root.quaternion.setFromEuler(tilt);
}

// ---- Flocks and herds ---------------------------------------------------------------------------------------------
const grazers: Grazer[] = [];
function herd(kind: string, n: number, home: number[], small: number, big: number, feed: string): Grazer[] {
    const mates: Grazer[] = [];
    for (let i = 0; i < n; i++) grazers.push(new Grazer(kind, home, mates, small + (big - small) * hash1(i * 5.1 + home[0]), feed));
    return mates;
}
export const flock = herd("sheep", 14, [-52.5, 33.5, 8.2], 0.86, 1.05, "graze");
herd("cow", 3, [49.6, 31.4, 4.0], 0.95, 1.04, "graze");
herd("pig", 2, [66.8, 4.2, 1.9], 0.8, 1.02, "graze");
herd("goat", 4, [-44.5, 19.2, 3.6], 0.88, 1.04, "graze");
herd("cat", 1, [31.0, 16.2, 1.1], 1, 1, "idle");
// Waits in the mill yard until its sacks are loaded.
herd("donkey", 1, [-25.0, 7.4, 0.7], 0.98, 0.98, "idle");
herd("hen", 5, [27.6, -13.2, 2.2], 0.9, 1.08, "peck");
herd("cock", 1, [28.6, -12.4, 2.0], 1, 1, "peck");
herd("hen", 4, [30.4, 17.6, 2.0], 0.9, 1.08, "peck");
herd("hen", 4, [-25.8, 6.6, 1.5], 0.9, 1.08, "peck");
herd("goose", 4, [10.6, 14.2, 2.2], 0.92, 1.06, "peck");
for (const g of grazers) slope(g.actor, 0.4);

// ---- The dog runs round the flock, then sits with the shepherd ------------------------------------------------------
const dog = make("dog", 1);
dog.stand(-45.6, 31.2, -1.2);
solid(dog);
dog.play("idle", 0);
let dogWait = 5, dogLeg = 0;
let dogPath: number[][] = [];
function moveDog(dt: number): void {
    if (dogPath.length === 0) {
        dogWait -= dt;
        if (dogWait < 0) {
            const turn = dogLeg % 2 === 0 ? 1 : -1;
            for (let i = 1; i < 9; i++) {
                const a = 0.1 + turn * (i / 9) * 6.283;
                dogPath.push([-52.5 + Math.cos(a) * 9.6, 33.5 + Math.sin(a) * 9.4]);
            }
            dogPath.push([-45.6, 31.2]);
            dogLeg++;
            dog.speed = Math.max(gaits.dog.trot, 2.4);
            dog.play("trot", 0.3);
        }
        return;
    }
    const p = dogPath[0];
    if (dog.toward(p[0], p[1], dt, dogPath.length === 1 ? 0.2 : 1.2)) dogPath.shift();
    slope(dog, 0.3);
    if (dogPath.length === 0) {
        dog.play("idle", 0.4);
        dogWait = 14 + hash1(dogLeg) * 14;
    }
}

// ---- Ducks --------------------------------------------------------------------------------------------------------
type Duck = { actor: Actor; x: number; z: number; tx: number; tz: number; rest: number; seed: number };
const ducks: Duck[] = [];
for (let i = 0; i < 6; i++) {
    const a = make("duck", 0.94 + 0.12 * hash1(i * 2.2)), x = (i < 4 ? 4.4 : -3.6) + hash1(i) * 2.4, z = (i < 4 ? 17.5 : 25.4) + hash1(i + 9) * 2.4;
    a.stand(x, z, hash1(i + 4) * 6.28, 0);
    a.play("swim", 0, i * 0.5);
    ducks.push({ actor: a, x, z, tx: x, tz: z, rest: hash1(i + 2) * 5, seed: i * 31.7 });
}
function moveDucks(dt: number): void {
    for (let i = 0; i < ducks.length; i++) {
        const d = ducks[i], a = d.actor;
        if (d.rest > 0) {
            d.rest -= dt;
            if (d.rest <= 0) {
                for (let k = 0; k < 12; k++) {
                    const t = hash1(d.seed += 1.1) * 6.283, r = 1.2 + hash1(d.seed += 1.3) * 3, x = d.x + Math.cos(t) * r, z = d.z + Math.sin(t) * r;
                    if (Math.abs(riverDistance(x, z)) < riverHalf() - 1.4 && Math.hypot(x - 2.5, z - 20) < 11 && (Math.abs(x + 7) > 1.6 || z < 26)) {
                        d.tx = x;
                        d.tz = z;
                        break;
                    }
                }
                a.play("swim", 0.5);
            }
        } else if (a.toward(d.tx, d.tz, dt, 0.25)) {
            d.x = a.x;
            d.z = a.z;
            d.rest = 1 + hash1(d.seed += 1.7) * 6;
            if (hash1(d.seed += 0.9) < 0.4) a.play("dabble", 0.4);
        }
        a.root.position.y = 0;
        a.root.rotation.y = a.heading;
        // A ring spreads from the breast of the first few.
        if (i < 4) rings[i].set(a.x + Math.sin(a.heading) * 0.1, a.z + Math.cos(a.heading) * 0.1, 1, d.rest > 0 ? 0.35 : 0.8);
    }
}

// ---- Horse, cart and carter ---------------------------------------------------------------------------------------
const horse = make("horse", 1);
const moving = assets.gltf("assets/models/moving.glb").scene;
function piece(name: string): Group {
    const o = moving.getObjectByName(name);
    if (o === undefined) throw new Error("moving.glb has no " + name);
    const g = new Group();
    g.add(o.clone());
    dress(g, {});
    scene.add(g);
    return g;
}
solid(horse);
export const cart = piece("cart");
// Harness and halter, cut to this horse by dev/harness.py; the collar comes from the factory and leans back against the shoulders.
for (const [name, bone] of [["girth", "chest"], ["backstrap", "body"], ["noseband", "head"], ["headstall", "head"]]) {
    const strap = piece(name);
    horse.later(() => { horse.bone(bone).add(strap); });
}
if (made.horsecollar !== undefined) {
    // The factory's collar looks towards -X; here its hames look forward, and it lies round the foot of the neck, its top against the withers.
    const collar = new Group(), hang = new Group();
    collar.add(tool("horsecollar"));
    collar.rotation.y = Math.PI / 2;
    collar.scale.set(1, 1, 0.9);
    collar.position.y = -made.horsecollar.size[1] / 2;
    hang.add(collar);
    hang.rotation.x = -0.5;
    hang.position.set(0, -0.04, 0.06);
    horse.later(() => { horse.bone("withers").add(hang); });
}
/** Whether the horse is walking, for its hoofbeats. */
export const hoof = { moving: true };
const wheels = [piece("cartwheel"), piece("cartwheel")];
const carter = folkKind("driver", { from: 6, to: 20.4 });
carter.play("lead", 0);
/** How fast the recorded man walks who leads the horse; his steps keep to the horse's. */
const LEADS = moveOf("driver", "lead").speed;
const HITCH = 2.32, RADIUS = 0.655;
// Out over the bridge and through the square, a turn on the east road, and home again.
const road: number[][] = [
    [-27.62, 14], [-27.62, 7.6], [-27.6, 4.6], [-27.1, 2.2], [-26.2, -3.5], [-22.2, -12.6], [-14.8, -19.4], [-9.4, -21.8], [BRIDGE.x, -22], [13.6, -22], [17.4, -21.4], [20.6, -21.5], [24.4, -21.5], [30.2, -19.9], [40, -19.7], [48, -17.2], [55, -13.6], [59.5, -10.2], [62.6, -11.6],
    [62.0, -14.6], [57, -15.0], [48, -16.6], [39, -19.4], [30.4, -19.9], [24.2, -21.5], [20.6, -21.6], [17.4, -21.7], [13.6, -22], [BRIDGE.x, -22], [-9.4, -22.0], [-15.2, -19.8], [-22.8, -12.4], [-26.6, -3.2], [-27.2, 2.2], [-27.6, 4.6], [-27.62, 7.8], [-28.6, 11], [-30.2, 13.6], [-32.4, 17.6], [-30.6, 20.8], [-27.8, 18.6],
];
let leg = 1, spin = 0;
horse.stand(road[0][0], road[0][1], Math.PI);
horse.play("walk", 0);
const axle = new Vector3(road[0][0], 0, road[0][1] + HITCH);
const flat = new Vector3(), pose = new Euler();
pose.order = "YXZ";
let halted = false;
const onBridge = (x: number, z: number, more: number): boolean => Math.abs(z + 22) < 3 && Math.abs(x - BRIDGE.x) < BRIDGE.half + more;
/** Puts the cart on the bridge, coming up its western side. */
export function sendCart(): void {
    horse.stand(-4.4, -22, Math.PI / 2);
    axle.set(-4.4 - HITCH, 0, -22);
    // On to the middle of the bridge, wherever that stands in the list.
    leg = Math.max(0, road.findIndex((p) => p[0] === BRIDGE.x));
}
function moveCart(dt: number): void {
    const p = road[leg], out = Math.abs(p[0] - BRIDGE.x) < BRIDGE.half + 3 && Math.abs(p[1] + 22) < 1.5;
    bridge.wanted = out;
    bridge.cart = onBridge(horse.x, horse.z, 3.2) || onBridge(axle.x, axle.z, 1.4);
    // Waits at the foot of the bridge until people have cleared it.
    const wait = out && bridge.walkers > 0 && !onBridge(horse.x, horse.z, 1.0) && onBridge(horse.x, horse.z, 3.4);
    hoof.moving = !wait;
    if (wait !== halted) {
        halted = wait;
        horse.play(wait ? "idle" : "walk", 0.5);
        carter.play(wait ? "rest" : "lead", 0.5);
    }
    if (!wait) {
        horse.speed = 1.05;
        carter.tempo(horse.speed / LEADS);
        if (horse.toward(p[0], p[1], dt, 1.3)) leg = (leg + 1) % road.length;
    }
    slope(horse, 0.75);
    // The cart trails behind the point where the shafts hang.
    const ax = axle.x, az = axle.z;
    flat.set(horse.x - axle.x, 0, horse.z - axle.z).normalize();
    axle.set(horse.x - flat.x * HITCH, 0, horse.z - flat.z * HITCH);
    const y = walkHeight(axle.x, axle.z), h = Math.atan2(flat.x, flat.z), side = 0.86, gl = walkHeight(axle.x + Math.cos(h) * side, axle.z - Math.sin(h) * side), gr = walkHeight(axle.x - Math.cos(h) * side, axle.z + Math.sin(h) * side);
    const pitch = -Math.atan2(horse.root.position.y - y, HITCH) * 0.9 - 0.03;
    pose.set(pitch, h, Math.atan2(gl - gr, side * 2) * 0.8);
    cart.position.set(axle.x, (gl + gr) * 0.5 + RADIUS + 0.06, axle.z);
    cart.quaternion.setFromEuler(pose);
    spin += Math.hypot(axle.x - ax, axle.z - az) / RADIUS;
    for (let i = 0; i < 2; i++) {
        const e = i === 0 ? 1 : -1;
        wheels[i].position.set(axle.x + Math.cos(h) * 0.93 * e, (i === 0 ? gl : gr) + RADIUS, axle.z - Math.sin(h) * 0.93 * e);
        pose.set(spin, h, 0);
        wheels[i].quaternion.setFromEuler(pose);
    }
    // The carter walks at the horse's left cheek.
    const s = Math.sin(horse.heading), c = Math.cos(horse.heading), cx = horse.x + c * 0.84 + s * 0.72, cz = horse.z - s * 0.84 + c * 0.72;
    carter.stand(cx, cz, horse.heading);
    blockers[0] = { x: horse.x, z: horse.z, r: 1.15 };
    blockers[1] = { x: axle.x, z: axle.z, r: 1.55 };
    tie(dt);
}
// The halter: from the hand to the ring under the horse's jaw, the rest of the rope hanging from the hand.
const halter = new Hanging(9, 0.6, 0.009), loose = new Hanging(6, 0.42, 0.0085);
const ring = new Object3D(), fist = new Object3D(), pa = new Vector3(), pb = new Vector3();
ring.position.set(0.06, -0.31, 0.12);
horse.later(() => { horse.bone("head").add(ring); });
fist.position.set(-0.013, -0.075, 0.02);
carter.later(() => { carter.bone("handR").add(fist); });
function tie(dt: number): void {
    if (carter.hidden || !carter.root.visible) {
        halter.hide();
        loose.hide();
        return;
    }
    ring.getWorldPosition(pa);
    fist.getWorldPosition(pb);
    halter.swing(pb, pa, dt);
    loose.swing(pb, undefined, dt);
}

const spot = new Vector3();
/** Where one of the sheep is; k picks which. */
export function flockAt(k: number): Vector3 {
    const a = flock[Math.min(flock.length - 1, Math.floor(k * flock.length))].actor;
    return spot.set(a.x, a.root.position.y + 0.6, a.z);
}
let here = 0;
/** `afoot`: the player walks, so the eye is somebody to step aside for. */
export function liveBeasts(dt: number, eye: Vector3, afoot: boolean): void {
    for (let i = 0; i < 3 && here < all.length; i++) all[here++].wake();
    const night = clock.hour < 5 || clock.hour > 21.5;
    // Who is about, for those who would rather not be trodden on.
    threats.length = 0;
    for (const a of people) if (!a.hidden) threats.push({ x: a.x, z: a.z, moves: a.drive > 0.1, dog: false });
    if (afoot) threats.push({ x: eye.x, z: eye.z, moves: true, dog: false });
    threats.push({ x: dog.x, z: dog.z, moves: dogPath.length > 0, dog: true });
    for (const g of grazers) if (!night) g.move(dt);
    moveDog(dt);
    moveDucks(dt);
    moveCart(dt);
    for (const a of all) a.tend(eye, dt);
}
void shepherd;

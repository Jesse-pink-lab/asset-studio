// Who lives here and what they are busy with. Every movement was solved for the body that makes it (art/motion), so a role is a place, a movement
// and the things that belong to it.
import { AnimationClip, Material, Mesh, MeshStandardMaterial, Object3D, SRGBColorSpace, Texture, Vector3 } from "three";
import { assets, scene } from "clay";
import { clock } from "../day";
import { groundHeight, siteHeight, walkHeight } from "../world/height";
import { BRIDGE, CHOP, fields, hoers, JETTY, site, stalls, WELL } from "../world/layout";
import { hash1 } from "../world/noise";
import { Actor, Route, Stop } from "./actor";
import { tool } from "./gear";
import { made } from "./made";
import { TELLER } from "./mien";
import { Move, moves } from "./moves";
import { newfolk } from "./newfolk";

type Person = { scene: Object3D; animations: AnimationClip[] };
const cast: Record<string, Person> = {
    miller: assets.gltf("assets/models/folk/miller.glb"),
    smith: assets.gltf("assets/models/folk/smith.glb"),
    farmer: assets.gltf("assets/models/folk/farmer.glb"),
    carter: assets.gltf("assets/models/folk/carter.glb"),
    woman: assets.gltf("assets/models/folk/woman.glb"),
    maid: assets.gltf("assets/models/folk/maid.glb"),
    goodwife: assets.gltf("assets/models/folk/goodwife.glb"),
    monk: assets.gltf("assets/models/folk/monk.glb"),
    boy: assets.gltf("assets/models/folk/boy.glb"),
    girl: assets.gltf("assets/models/folk/girl.glb"),
    farmer2: assets.gltf("assets/models/folk/farmer2.glb"),
    farmer3: assets.gltf("assets/models/folk/farmer3.glb"),
    carter2: assets.gltf("assets/models/folk/carter2.glb"),
    woman2: assets.gltf("assets/models/folk/woman2.glb"),
    woman3: assets.gltf("assets/models/folk/woman3.glb"),
    goodwife2: assets.gltf("assets/models/folk/goodwife2.glb"),
    boy2: assets.gltf("assets/models/folk/boy2.glb"),
    girl2: assets.gltf("assets/models/folk/girl2.glb"),
};
// People ordered from the factory join the cast.
for (const [name, p] of Object.entries(newfolk)) cast[name] = p;
// Sisters: the same body and movements in another dress and with other hair (art/sister.py), so that no two people in one picture look the same.
const bodies: Record<string, string> = {};
function sister(kind: string, of: string, skin: Texture | undefined, wear: Texture): void {
    const s = cast[of].scene.clone(), done = new Map<string, Material>();
    for (const t of [skin, wear]) if (t !== undefined) t.colorSpace = SRGBColorSpace;
    s.traverse((o: Object3D): void => {
        if (!(o instanceof Mesh) || !(o.material instanceof MeshStandardMaterial)) return;
        const old = o.material, key = o.name.startsWith("wear") ? "wear" : "skin";
        let m = done.get(key);
        if (m === undefined) {
            const c = old.clone();
            if (key === "wear") c.map = wear;
            else if (skin !== undefined) c.map = skin;
            m = c;
            done.set(key, m);
        }
        o.material = m;
    });
    cast[kind] = { scene: s, animations: cast[of].animations };
    bodies[kind] = of;
}
sister("baker", "maid", assets.texture("assets/textures/folk/baker_skin.jpg"), assets.texture("assets/textures/folk/baker_wear.jpg"));
sister("drawer", "maid", assets.texture("assets/textures/folk/baker_skin.jpg"), assets.texture("assets/textures/folk/drawer_wear.jpg"));
sister("guest", "carter", undefined, assets.texture("assets/textures/folk/guest_wear.jpg"));
sister("driver", "carter", undefined, assets.texture("assets/textures/folk/driver_wear.jpg"));
sister("shopper", "woman2", undefined, assets.texture("assets/textures/folk/shopper_wear.jpg"));
/** Something from the tool chest that stands about in the world. */
function put(name: string, x: number, y: number, z: number, turn: number, size = 1): void {
    const o = tool(name);
    o.position.set(x, y, z);
    o.rotation.y = turn;
    o.scale.setScalar(size);
    scene.add(o);
}

type Shift = { from: number; to: number };
export const people: Actor[] = [];
const routes: Route[] = [];
const shifts = new Map<Actor, Shift>();
/** People the camera looks for. */
export const roles: Record<string, Actor> = {};
/** Who has the bridge: the cart fills it, so it and the walkers take turns. */
export const bridge = { cart: false, wanted: false, walkers: 0 };
const spans = (a: Actor, more: number): boolean => Math.abs(a.z + 22) < 3 && Math.abs(a.x - BRIDGE.x) < BRIDGE.half + more;
const DAY: Shift = { from: 6.2, to: 20.2 }, LONG: Shift = { from: 5, to: 23.4 };

export function moveOf(kind: string, clip: string): Move { return moves[bodies[kind] ?? kind]?.[clip] ?? { secs: 1, speed: 0, hits: [], taps: [], track: [] }; }
function enter(kind: string, shift: Shift): Actor {
    const c = cast[kind], a = new Actor(c.scene, c.animations, 1);
    for (const q of c.animations) {
        const v = moveOf(kind, q.name).speed;
        if (v > 0) a.setPace(q.name, v);
    }
    // Children are quicker to smile.
    a.mood = kind.startsWith("boy") || kind.startsWith("girl") ? 0.45 + 0.35 * Math.random() : kind.startsWith("goodwife") ? -0.3 + 0.25 * Math.random() : 0.1 + 0.3 * Math.random();      // the goodwife smiles in her portrait already
    a.kind = kind;
    people.push(a);
    shifts.set(a, shift);
    return a;
}
/** Someone whom another module moves about. */
export function folkKind(kind: string, shift: Shift): Actor { return enter(kind, shift); }
function post(kind: string, x: number, z: number, heading: number, clip: string, shift: Shift = DAY, y?: number, a?: string, b?: string): Actor {
    const p = enter(kind, shift), play = p.has(clip) ? clip : p.has("rest") ? "rest" : cast[kind].animations[0].name;
    p.stand(x, z, heading, y);
    if (a !== undefined || b !== undefined) p.equip(clip, a === undefined ? undefined : tool(a), b === undefined ? undefined : tool(b));
    p.play(play, 0, hash1(people.length * 3.1) * moveOf(kind, play).secs);
    return p;
}
function roam(kind: string, stops: Stop[], gait: string, start: number, speed: number, shift: Shift = DAY, still = "rest"): Route {
    const a = enter(kind, shift);
    // Nobody's legs go faster than those of the person who was recorded, give or take a little.
    const own = moveOf(kind, gait).speed;
    a.speed = own > 0 ? Math.min(speed, own * 1.1) : speed;
    const r = new Route(a, stops, gait, start, 0.5, still);
    routes.push(r);
    return r;
}
/** World point and heading from a site's own frame. */
function from(id: string, x: number, z: number, turn: number): { x: number; z: number; h: number } {
    const s = site(id), c = Math.cos(s.ry), n = Math.sin(s.ry);
    return { x: s.x + x * c + z * n, z: s.z - x * n + z * c, h: s.ry + turn };
}
const PI = Math.PI;

// ---- The smithy ---------------------------------------------------------------------------------------------------
const floor = siteHeight("smithy") + 0.07, sm = from("smithy", -1.54, 0.43, 0);      // where he stands at the fire; the anvil is a quarter turn to his left
export const smith = post("smith", sm.x, sm.z, sm.h, "hammer", { from: 6, to: 22.5 }, floor, "hammer", "tongs2");
const cust = from("smithy", 1.9, 4.2, 2.8);
post("carter2", cust.x, cust.z, cust.h, "idle");

// ---- The mill -----------------------------------------------------------------------------------------------------
// Sacks go from the mill to the granary; whatever is put down or picked up happens indoors.
const inMill = { x: -18.4, z: -0.7 }, inStore = from("granary", 0, 0.6, 0);
const hauler = roam("miller", [
    { ...inMill }, { x: -21.0, z: -0.4 }, { x: -25.0, z: -1.9 }, { x: -25.2, z: -6.6 }, { x: -24.2, z: -11.4 }, { x: -26.7, z: -14.7 }, { x: from("granary", 0, 5.2, 0).x, z: from("granary", 0, 5.2, 0).z }, { x: inStore.x, z: inStore.z },
], "haul", 0, 0.91, LONG);
hauler.actor.equip("haul", tool("sack"));
export const chopper = post("carter", CHOP.x, CHOP.z + 0.95, PI, "chop", { from: 6.5, to: 19.5 }, undefined, "axe", "log");
for (let i = 0; i < 9; i++) put("log", CHOP.x - 0.85 - (i % 3) * 0.13 + 0.13, walkHeight(CHOP.x - 0.85, 3.1) + 0.153, 3.1 + Math.floor(i / 3) * 0.13 - 0.13, i * 1.3);
// The next ones stand ready before his right foot (his own frame: x to his left, z ahead). He takes each from the edge of this group.
const ready: number[][] = [[-0.385, 0.46, 0.4], [-0.44, 0.585, 2.1], [-0.34, 0.685, 3.3], [-0.5, 0.48, 5.0], [-0.46, 0.705, 1.2], [-0.56, 0.595, 4.1]];
for (const [lx, lz, turn] of ready) put("log", CHOP.x - lx, walkHeight(CHOP.x - lx, CHOP.z + 0.95 - lz) + 0.155, CHOP.z + 0.95 - lz, turn);
// These two really talked with each other when they were recorded; they stay in step.
roles.gossip = post("goodwife", -30.6, -4.4, -1.0, "gossip");
const together: [Actor, Actor][] = [[roles.gossip, post("woman2", -31.4, -3.6, 2.2, "talk")]];

// ---- Market -------------------------------------------------------------------------------------------------------
function stallSpot(i: number, x: number, z: number, turn: number): { x: number; z: number; h: number } {
    const s = stalls[i], c = Math.cos(s.ry), n = Math.sin(s.ry);
    return { x: s.x + x * c + z * n, z: s.z - x * n + z * c, h: s.ry + turn };
}
const sellers: [string, string][] = [["goodwife2", "sell"], ["woman3", "sell"], ["miller", "call"], cast.potter === undefined ? ["farmer3", "sell"] : ["potter", "call"]];
for (let i = 0; i < stalls.length; i++) { const q = stallSpot(i, i === 0 ? 0.25 : 0, -0.29, 0); post(sellers[i][0], q.x, q.z, q.h, sellers[i][1]); }
const buyer = stallSpot(0, -0.2, 1.15, PI);
roles.buyer = post("maid", buyer.x, buyer.z, buyer.h, "browse", DAY, undefined, "basket", "apple");
const b1 = stallSpot(1, -0.45, 1.42, PI - 0.1), b2 = stallSpot(2, 0.5, 1.45, PI + 0.12), b3 = stallSpot(3, 0.55, 1.3, PI);
post("woman2", b1.x, b1.z, b1.h, "talk");
post("goodwife", b2.x, b2.z, b2.h, "gossip");
post("monk", b3.x, b3.z, b3.h, "idle");
// At the crank of the well, on the side from which the drum lies to her right.
const WR = WELL.ry, wc = Math.cos(WR), ws = Math.sin(WR);
export const wellHand = post("drawer", WELL.x + 1.27 * wc - 0.58 * ws, WELL.z - 1.27 * ws - 0.58 * wc, WR, "crank");
post("carter", 22.2, -24.0, 1.95, "talk");
post("farmer", 23.3, -24.45, -1.2, "talk");
export const lutist = post("boy", 24.1, -13.4, 0.3, "lute", { from: 8, to: 23.2 }, undefined, "lute");
put("stool", 24.1, walkHeight(24.1, -13.4), -13.42, 0.3);
post("girl", 24.72, -11.95, -2.84, "listen", { from: 8, to: 21 });
put("stool", 24.72, walkHeight(24.72, -11.95), -11.95, 0.9);

// ---- The inn ------------------------------------------------------------------------------------------------------
const table = (x: number, z: number, turn: number): { x: number; z: number; h: number } => { const p = from("inn", x, 5.6, 0), c = Math.cos(p.h + 0.08), n = Math.sin(p.h + 0.08); return { x: p.x + z * n, z: p.z + z * c, h: p.h + 0.08 + turn }; };
type Guest = { kind: string; clip: string; x: number; e: number };
const guests: Guest[] = [{ kind: "carter2", clip: "drink", x: -3.9, e: -1 }, { kind: "guest", clip: "drink", x: -3.9, e: 1 }, { kind: "farmer2", clip: "tell", x: 4.2, e: -1 }, { kind: "farmer3", clip: "drink", x: 4.2, e: 1 }];
for (const { kind, clip, x, e } of guests) {
    const q = table(x, e * 0.78, e < 0 ? 0 : PI), mid = from("inn", x, 5.6, 0);
    roles[clip === "tell" ? "teller" : `drinker${x < 0 ? 1 : 2}${e < 0 ? "a" : "b"}`] = post(kind, q.x, q.z, q.h, clip, { from: 9, to: 23.8 }, groundHeight(mid.x, mid.z), "mug");
}
// The one at the far table tells a story: he has eyes that go from listener to listener (mien.ts).
roles.teller.nature(TELLER, 7);
const listeners = [roles.drinker2b, roles.drinker1a, roles.drinker1b], faces: Vector3[] = listeners.map(() => new Vector3());
/** After the recordings have been played: eyes and faces. */
export function faceFolk(dt: number, eye: Vector3): void {
    const t = roles.teller;
    if (t.mien === undefined || t.hidden) return;
    listeners.forEach((a, i) => { if (a.awake) { a.bone("head").getWorldPosition(faces[i]); faces[i].y += 0.08; } else faces[i].set(t.x + Math.sin(t.heading) * 1.6, 1.2, t.z + Math.cos(t.heading) * 1.6); });
    t.look(dt, { faces, player: eye.distanceTo(t.root.position) < 5 ? eye : undefined });
}
// She sweeps the yard before the inn: bent over, one forearm braced on the knee, no two strokes alike, as a farmer under the trees did it (art/motion/jobs_real.py, sweep).
roles.sweeper = post("woman", 26.2, -27.2, -1.2, "sweep", { from: 6, to: 11 }, undefined, "besom");

// ---- The dairy: beside the gardener's cottage, a churn in front of her, the dash in her hands -------------------------
if (cast.dairywoman !== undefined && made.churn !== undefined && made.dash !== undefined) {
    const DAIRY = { x: 29.45, z: 17.7, h: 1.25 };
    roles.dairy = post("dairywoman", DAIRY.x, DAIRY.z, DAIRY.h, "churn", { from: 6.2, to: 19.4 }, undefined, "dash");
    put("churn", DAIRY.x + 0.36 * Math.sin(DAIRY.h) + 0.03 * Math.cos(DAIRY.h), walkHeight(DAIRY.x, DAIRY.z), DAIRY.z + 0.36 * Math.cos(DAIRY.h) - 0.03 * Math.sin(DAIRY.h), DAIRY.h);
}

// ---- Fields, garden and water -------------------------------------------------------------------------------------
// The mowers have a module of their own: harvest.ts.
for (const h of hoers) {
    const f = fields[h.field], c = Math.cos(f.ry), s = Math.sin(f.ry), who = h.field === 4 ? "goodwife" : "woman3", a = post(who, f.x + h.x * c + h.z * s, f.z - h.x * s + h.z * c, f.ry + PI / 2, "hoe", { from: 7, to: 19 }, undefined, "hoe", "weed");
    if (h.field === 4) roles.gardener = a;
    // Weeds where she bends down and where the hoe works; the one she pulls out of the tuft belongs to her movement.
    const tuft: number[][] = [[-0.255, 0.525, 1.9, 0.85], [-0.1, 0.56, 3.4, 0.75], [-0.275, 0.415, 4.4, 0.7], [-0.36, 0.5, 0.8, 1.05], [-0.185, 0.62, 2.7, 0.9], [-0.45, 0.93, 2.2, 0.75], [-0.34, 1.0, 0.6, 0.8], [-0.55, 1.02, 3.9, 0.7]], cw = Math.cos(f.ry + PI / 2), sw = Math.sin(f.ry + PI / 2);
    for (const [lx, lz, turn, size] of tuft) { const x = a.x + lx * cw + lz * sw, z = a.z - lx * sw + lz * cw; put("weed", x, walkHeight(x, z), z, turn, size); }
}

// On the edge at the end of the jetty, legs over the water.
const jy = Math.cos(JETTY.ry), jn = Math.sin(JETTY.ry), jl = JETTY.length - 0.08, jx = JETTY.x + jy * jl + jn * -0.3, jz = JETTY.z - jn * jl + jy * -0.3;
export const angler = post("farmer", jx, jz, PI / 2 + JETTY.ry, "fish", { from: 5, to: 21.5 }, JETTY.y, "rod");
// The old fisherwoman (one sentence to the factory) tells him from the bank how it is really done.
if (cast.fisherwoman !== undefined) post("fisherwoman", jx - 4.0, jz + 4.2, 2.4, "chat", { from: 5.5, to: 20.5 });
/** Where the float rides: 2.9 m out, a little to his left. */
export const float = new Vector3(jx + jy * 2.9 + jn * 0.25, 0, jz - jn * 2.9 + jy * 0.25);

// Washerwoman: her tub stands on the bank below cottage D, a few steps from the water.
let wx = 12;
while (wx > 3 && groundHeight(wx, 6.4) > 0.16) wx -= 0.1;
export const washing = { x: wx + 1.9, z: 6.4 };
roles.washer = post("goodwife2", washing.x, washing.z, -PI / 2, "wash", { from: 6.5, to: 18.5 }, undefined, "wetlinen");
put("washtub", washing.x - 0.56, walkHeight(washing.x - 0.56, washing.z - 0.09), washing.z - 0.09, -PI / 2);

// ---- Walkers ------------------------------------------------------------------------------------------------------
const shopper = roam("shopper", [
    { x: 27.8, z: 12.2, wait: 3 }, { x: 25.6, z: 5.5 }, { x: 26.4, z: -4 }, { x: 29.4, z: -9.2 }, { x: 29.3, z: -13.0 }, { x: 28.6, z: -15.2 }, { x: 28.1, z: -18.2 }, { x: 27.2, z: -22.3, wait: 5, face: 1.2 }, { x: 28.6, z: -18.4 }, { x: 33.8, z: -20.9 },
    { x: 37.6, z: -14.5 }, { x: 34.5, z: -8.2 }, { x: 28.4, z: -5.2 }, { x: 25.7, z: 4.2 },
], "basket", 2, 1.09, DAY, "basket_rest");
shopper.actor.equip("basket", tool("basket"));
shopper.actor.equip("basket_rest", tool("basket"));
const baker = roam("baker", [
    { x: 16.6, z: -36.8, wait: 4 }, { x: 14.6, z: -30.6 }, { x: 17.0, z: -28.4 }, { x: 19.2, z: -25.6 }, { x: 18.6, z: -21.6 }, { x: 17.9, z: -18.8 }, { x: 18.3, z: -14.0 }, { x: 19.8, z: -12.1 }, { x: 21.6, z: -11.4, wait: 5, face: 0.9 }, { x: 22.4, z: -13.4 }, { x: 23.0, z: -16.6 }, { x: 23.9, z: -18.4 }, { x: 23.7, z: -21.6 }, { x: 20.9, z: -23.3 }, { x: 19.2, z: -25.9 }, { x: 17.1, z: -28.7 }, { x: 15.0, z: -31.4 },
], "tray", 3, 1.12, DAY, "tray_rest");
baker.actor.equip("tray", tool("loaves"));
baker.actor.equip("tray_rest", tool("loaves"));
// The chapel hill falls away with 94 in a hundred towards the village: he prays at its foot with the chapel before him. Up there one foot was half a metre under the other.
roam("monk", [
    { x: 35.4, z: -46.6, wait: 7, face: 3.1 }, { x: 34.4, z: -43 }, { x: 33.6, z: -38.5 }, { x: 32.6, z: -29.5 }, { x: 31.9, z: -26.4, wait: 6, face: -1.0 }, { x: 32.2, z: -28.6 }, { x: 33.0, z: -36 }, { x: 34.0, z: -41.5 },
], "pray", 2, 0.89);
// Over the bridge and back, a pair in step.
const crossing: Stop[] = [
    { x: 17.2, z: -19.4 }, { x: 13.9, z: -21.4 }, { x: 2.5, z: -21.3 }, { x: -8.6, z: -21.4 }, { x: -15, z: -18.6 }, { x: -22.2, z: -11.6 }, { x: -26, z: -2 }, { x: -27.2, z: 9, wait: 5, face: 1.2 },
    { x: -25.4, z: -3.4 }, { x: -21.2, z: -13.6 }, { x: -14, z: -20.6 }, { x: -8.4, z: -22.6 }, { x: 2.5, z: -22.7 }, { x: 13.8, z: -22.7 }, { x: 16.4, z: -20.9 }, { x: 16.9, z: -17.6, wait: 6, face: 1.0 },
];
roam("carter2", crossing, "walk", 1, 0.97);
roam(cast.dairywoman === undefined ? "goodwife" : "dairywoman", crossing.map((s): Stop => ({ ...s, x: s.x + 0.35, z: s.z + (s.x < 14 && s.x > -9 ? 0.75 : 0.85) })), "walk", 1, 0.97);
roam("farmer2", crossing, "walk", 9, 1.2);
// Down the meadow road.
roam("farmer3", [{ x: 31, z: 21.5 }, { x: 37, z: 30 }, { x: 45, z: 38.4 }, { x: 57, z: 46, wait: 8 }, { x: 44, z: 38 }, { x: 36, z: 28.4 }, { x: 32.6, z: 19.6 }, { x: 29.8, z: 13.4 }, { x: 25.8, z: 3.5 }, { x: 26.2, z: -5.5, wait: 4 }, { x: 26.0, z: 4.6 }, { x: 28.8, z: 13.2 }], "walk", 0, 1.12);
// Two children swing round each other on the square, west of the cross: one centre for both, one beat.
const DANCE = { x: 20.7, z: -14.8, h: 0.4 }, dancers = ["girl2", "boy2"].map((k) => post(k, DANCE.x, DANCE.z, DANCE.h, "ring", { from: 8, to: 19.6 }));
roles.dance = dancers[0];
together.push([dancers[0], dancers[1]]);

// Shepherd above the pasture.
export const shepherd = post("farmer3", -44.5, 30.2, -1.5, "lean", { from: 5.5, to: 20.8 }, undefined, "crook");

roles.smith = smith;
roles.chopper = chopper;
roles.well = wellHand;
roles.lute = lutist;
roles.angler = angler;
roles.shepherd = shepherd;
roles.miller = hauler.actor;
roles.baker = baker.actor;
roles.shopper = shopper.actor;

// ---- Every frame ------------------------------------------------------------------------------------------------
let arrived = 0, lastHour = -1;
/** What nobody walks into: horse and cart. */
export const blockers: { x: number; z: number; r: number }[] = [];
/** People give way to each other: whoever walks is eased aside before they touch. */
function giveWay(dt: number): void {
    for (const r of routes) {
        const a = r.actor;
        if (a.hidden || !a.awake) continue;
        let px = 0, pz = 0;
        const push = (x: number, z: number, room: number): void => {
            const dx = a.x - x, dz = a.z - z, d = Math.hypot(dx, dz);
            if (d >= room || d < 1e-3) return;
            // Straight ahead counts as slightly to one side, so that they pass on the right.
            const fx = Math.sin(a.heading), fz = Math.cos(a.heading), side = dx * -fz + dz * fx, e = side > -0.05 ? 1 : -1, k = (room - d) / room;
            px += (dx / d) * k * 0.6 + -fz * e * k;
            pz += (dz / d) * k * 0.6 + fx * e * k;
        };
        for (const b of people) if (b !== a && !b.hidden && b.awake) push(b.x, b.z, 0.78);
        for (const b of blockers) push(b.x, b.z, b.r);
        if (px !== 0 || pz !== 0) a.shift(px * dt * 1.5, pz * dt * 1.5);
    }
}
export function liveFolk(dt: number, eye: Vector3, ahead: Vector3): void {
    for (let i = 0; i < 3 && arrived < people.length; i++) people[arrived++].wake();
    for (const [a, b] of together) if (a.awake && b.awake && Math.abs(a.clock() - b.clock()) > 0.03) b.seek(a.clock());
    giveWay(dt);
    let crossing = 0;
    for (const r of routes) {
        const a = r.actor, on = spans(a, 1.2);
        if (on) crossing++;
        // Stand aside at the foot of the bridge while the cart is on it or waiting for it.
        r.patience = !on && spans(a, 2.4) && (bridge.cart || bridge.wanted) && r.heading() ? 1.1 : r.patience - dt;
        const hold = r.patience > 0;
        r.pause(hold);
        if (hold) a.coast(dt);
        else r.move(dt);
    }
    bridge.walkers = crossing;
    // When a shift ends, people leave or arrive while nobody is looking their way; only a jump of the clock changes everything at once.
    const jump = Math.abs(clock.hour - lastHour) > 0.12;
    lastHour = clock.hour;
    for (const a of people) {
        const s = shifts.get(a)!, off = clock.hour < s.from || clock.hour > s.to;
        if (off !== a.hidden) {
            const dx = a.root.position.x - eye.x, dz = a.root.position.z - eye.z, d = Math.hypot(dx, dz);
            if (jump || d > 60 || (dx * ahead.x + dz * ahead.z) / (d + 1e-6) < 0.35) a.hidden = off;
        }
        a.tend(eye, dt);
    }
}

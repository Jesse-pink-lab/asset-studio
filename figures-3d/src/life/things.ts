// Gear that moves with the people who work it: well, hoist, bell, inn sign, boat, and the forge that answers the hammer and bellows.
import { CylinderGeometry, Euler, Group, Matrix4, Mesh, MeshStandardMaterial, Object3D, Vector3 } from "three";
import { assets, scene } from "clay";
import { clock } from "../day";
import { dress } from "../render/materials";
import { siteHeight, walkHeight } from "../world/height";
import { JETTY, site, WELL } from "../world/layout";
import { forge } from "../world/lamps";
import { mark } from "../world/town";
import { part } from "../world/millworks";
import { angler, float, moveOf, smith, wellHand } from "./folk";
import { tool } from "./gear";
import { strike } from "./air";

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
const hemp = new MeshStandardMaterial({ color: 0x8a744c, roughness: 0.95 });
function rope(r = 0.014): Mesh {
    const m = new Mesh(new CylinderGeometry(r, r, 1, 7), hemp);
    m.castShadow = true;
    m.receiveShadow = true;
    scene.add(m);
    return m;
}
const a = new Vector3(), b = new Vector3(), d = new Vector3(), UP = new Vector3(0, 1, 0);
function span(m: Mesh, from: Vector3, to: Vector3): void {
    d.subVectors(to, from);
    const len = Math.max(0.001, d.length());
    m.position.addVectors(from, to).multiplyScalar(0.5);
    m.scale.set(1, len, 1);
    m.quaternion.setFromUnitVectors(UP, d.multiplyScalar(1 / len));
}
const e0 = new Vector3(), e1 = new Vector3();
/** A line of several pieces that hangs down in the middle. */
function slack(parts: Mesh[], from: Vector3, to: Vector3, drop: number): void {
    const n = parts.length, at = (t: number, out: Vector3): Vector3 => { out.lerpVectors(from, to, t).y -= 4 * drop * t * (1 - t); return out; };
    for (let i = 0; i < n; i++) span(parts[i], at(i / n, e0), at((i + 1.04) / n, e1));
}

// Well: the drum turns with the maid's hand; the rope winds one way for a while, then the other.
const wy = walkHeight(WELL.x, WELL.z) + 1.12, windlass = piece("windlass"), bucket = piece("bucket"), line = rope();
windlass.position.set(WELL.x, wy, WELL.z);
const wellTurn = new Euler();
wellTurn.order = "YXZ";
let wound = 0, before = 0;
/** Reads a value filed 15 times a second with a movement. */
function follow(track: number[], time: number, secs: number): number {
    if (track.length === 0) return 0;
    const at = ((time % secs) + secs) % secs / secs * (track.length - 1), i = Math.min(track.length - 2, Math.floor(at));
    return track[i] + (track[i + 1] - track[i]) * (at - i);
}

// Mill hoist: a sack goes up to the hatch, waits, and the empty rope comes down.
const top = mark("mill.hoist").at, load = part("sack"), cable = rope(0.016);
scene.add(load);
let lift = 0;

// Bell, sign, boat.
const bellAt = mark("chapel.bell"), bell = piece("bell"), sign = piece("sign"), boat = piece("boat"), painter = Array.from({ length: 9 }, () => rope(0.0105));
bell.position.copy(bellAt.at);
const inn = site("inn"), c = Math.cos(inn.ry), s = Math.sin(inn.ry);
sign.position.set(inn.x + 2.35 * c + 4.42 * s, siteHeight("inn") + 3.44, inn.z - 2.35 * s + 4.42 * c);
const jc = Math.cos(JETTY.ry), js = Math.sin(JETTY.ry), post = new Vector3(JETTY.x + jc * 4.9 + js * 0.785, JETTY.y + 0.40, JETTY.z - js * 4.9 + jc * 0.785), berth = new Vector3(JETTY.x + jc * 3.5 + js * 2.0, 0, JETTY.z - js * 3.5 + jc * 2.0);
const swing = new Euler();
swing.order = "YXZ";
/** `hourly` is off during the tour, whose clock jumps between shots; the tour rings the bell itself. */
export const toll = { at: -99, count: 0, hourly: true };
let last = 0, rang = -1;
/** Did the movement pass this moment since the last frame? */
function landed(at: number, now: number, secs: number): boolean { return last <= now ? at > last && at <= now : at > last && at <= secs || at <= now; }
// Fishing line from the tip of the rod to the float.
const tip = new Object3D(), thread = new Mesh(new CylinderGeometry(0.0022, 0.0022, 1, 5), new MeshStandardMaterial({ color: 0xd8d2c0, roughness: 0.7 }));
tip.position.set(0, 2.5, 0.144);
angler.later(() => { angler.held("fish")?.add(tip); });
scene.add(thread);

// Beside the smithy: a cart in for repair, propped on blocks where its wheel is off, the wheel leaning against it with a gap in its rim.
{
    const x = forgeAtX(6.3, 2.0), z = forgeAtZ(6.3, 2.0), y = walkHeight(x, z), turn = site("smithy").ry + 0.35, wreck = piece("cart"), good = piece("cartwheel"), off = piece("cartwheel"), c = Math.cos(turn), n = Math.sin(turn);
    wreck.position.set(x, y + 0.715, z);
    wreck.rotation.y = turn;
    // Its load has been taken off.
    wreck.traverse((o: Object3D): void => { if (o.name.startsWith("sack")) o.visible = false; });
    good.position.set(x + 0.93 * c, y + 0.655, z - 0.93 * n);
    good.rotation.y = turn;
    const lean = new Euler();
    lean.order = "YXZ";
    lean.set(0, turn + Math.PI / 2 - 0.25, 1.28);
    off.position.set(x - 1.28 * c + 0.75 * n, y + 0.62, z + 1.28 * n + 0.75 * c);
    lean.set(0, turn, 0.3);
    off.quaternion.setFromEuler(lean);
}
function forgeAtX(lx: number, lz: number): number { const s = site("smithy"); return s.x + lx * Math.cos(s.ry) + lz * Math.sin(s.ry); }
function forgeAtZ(lx: number, lz: number): number { const s = site("smithy"); return s.z - lx * Math.sin(s.ry) + lz * Math.cos(s.ry); }
// Bellows: the smith pulls the lever's long end down by a toggle on a rope, its short end lifts the upper board, the folds follow, and when he lets go
// the board's weight blows the air out and draws the handle up again.
const forgeAt = site("smithy"), fy = siteHeight("smithy") + 0.07;
const bellows = new Group(), upper = piece("bellowsBoard"), under = piece("bellowsBoard"), lever = piece("lever"), link = rope(0.011), ribs: Group[] = [];
bellows.position.set(forgeAtX(-2.74, -0.89), fy, forgeAtZ(-2.74, -0.89));
bellows.rotation.y = forgeAt.ry + Math.PI / 2;
scene.add(bellows);
for (let i = 0; i < 6; i++) ribs.push(piece("rib"));
for (const o of [upper, under, ...ribs]) bellows.add(o);
const PIN = [-2.41, 2.35, -1.47], LONG = 1.5, DROP = 0.86, HIGH = 1.82;
lever.position.set(forgeAtX(PIN[0], PIN[2]), fy + PIN[1], forgeAtZ(PIN[0], PIN[2]));
const tilt = new Euler();
tilt.order = "YXZ";
const pull = tool("pull"), cord = rope(0.008), basis = new Matrix4(), side = new Vector3(), eave = new Vector3(), ahead = new Vector3();
scene.add(pull);
let hang = HIGH, grasp = 0;
/** Moves handle, lever and boards; returns how hard the air comes, 0..1. */
function breatheForge(dt: number): number {
    const work = moveOf("smith", "hammer"), held = !smith.hidden && smith.awake && smith.current === "hammer" && work.track.length > 0 && follow(work.track, smith.clock(), work.secs) > 0.7;
    grasp = Math.max(0, Math.min(1, grasp + (held ? dt : -dt) / 0.18));
    const before = hang;
    if (held) {
        const h = smith.bone("handR");
        h.updateMatrixWorld(true);
        // Where the toggle lies in his fist, and which way it points: measured by art/motion/grips.py.
        a.set(-0.0161, -0.0781, 0.0261);
        h.localToWorld(a);
        side.set(-0.5, -0.304, 0.811).transformDirection(h.matrixWorld);
        hang += (a.y - fy - hang) * Math.min(1, dt * 22);
    } else hang += (HIGH - hang) * Math.min(1, dt * 0.8);
    const swing = Math.asin(Math.max(-0.5, Math.min(0.5, (hang + DROP - PIN[1]) / LONG))), open = 0.10 + 0.30 * Math.max(0, Math.min(1, (HIGH - hang) / 0.46));
    tilt.set(0, forgeAt.ry - Math.PI / 3, swing);
    lever.quaternion.setFromEuler(tilt);
    eave.set(LONG, 0, 0).applyQuaternion(lever.quaternion).add(lever.position);
    b.set(eave.x, fy + hang, eave.z);
    if (held) b.lerp(a, grasp);
    pull.position.lerp(b, Math.min(1, dt * 25 + (pull.position.lengthSq() < 0.01 ? 1 : 0)));
    // The rope runs up to the lever's end; the toggle lies as the fist holds it.
    d.subVectors(eave, pull.position).normalize();
    side.addScaledVector(d, -side.dot(d));
    if (side.lengthSq() < 0.01) side.set(d.y, -d.x, 0);
    side.normalize();
    ahead.crossVectors(side, d);
    basis.makeBasis(side, d, ahead);
    pull.quaternion.setFromRotationMatrix(basis);
    a.copy(d).multiplyScalar(0.74).add(pull.position);
    span(cord, a, eave);
    under.position.set(0, 0.92, 0);
    upper.position.set(0, 0.98, 0);
    upper.rotation.z = open;
    ribs.forEach((o, i) => {
        const v = (i + 0.5) / ribs.length;
        o.position.set(0, 0.95 + 0.03 * v, 0);
        o.rotation.z = open * v;
    });
    a.set(-0.56, 0, 0).applyQuaternion(lever.quaternion).add(lever.position);
    b.set(1.06 * Math.cos(open), 0.98 + 1.06 * Math.sin(open) + 0.1, 0).applyEuler(bellows.rotation).add(bellows.position);
    span(link, a, b);
    return Math.min(1, dt > 0 ? (Math.abs(hang - before) / dt) * 4 : 0);
}
export function moveThings(dt: number, time: number): void {
    // The drum follows the hands on the crank. Letting the bucket down is the same work backwards.
    const crank = moveOf("maid", "crank"), t = follow(crank.track, wellHand.clock(), crank.secs), turns = crank.track.length > 0 ? crank.track[crank.track.length - 1] / (2 * Math.PI) : 0;
    let step = (t - before) / (2 * Math.PI);
    if (Math.abs(step) > turns * 0.5) step -= Math.sign(step) * turns;
    before = t;
    if (!wellHand.hidden) wound = Math.max(0, Math.min(9.5, wound + step));
    if (wound > 9) wellHand.tempo(-1);
    if (wound < 0.5) wellHand.tempo(1);
    wellTurn.set(t, WELL.ry, 0);
    windlass.quaternion.setFromEuler(wellTurn);
    const drop = 0.55 + (9.5 - wound) * 0.2;
    a.set(WELL.x, wy - 0.1, WELL.z);
    b.set(WELL.x + 0.02 * Math.sin(time * 1.3), wy - drop, WELL.z + 0.02 * Math.cos(time * 1.1));
    span(line, a, b);
    bucket.position.set(b.x, b.y - 0.47, b.z);
    bucket.rotation.y = 0.3 * Math.sin(time * 0.7);

    lift = (lift + dt / 22) % 1;
    const low = walkHeight(top.x, top.z) + 0.95, h = lift < 0.4 ? lift / 0.4 : lift < 0.58 ? 1 : lift < 0.86 ? 1 - (lift - 0.58) / 0.28 : 0, k = h * h * (3 - 2 * h), y = low + (top.y - 1.0 - low) * k;
    a.set(top.x, top.y, top.z);
    b.set(top.x + 0.05 * Math.sin(time * 1.4) * (1 - k), y, top.z + 0.05 * Math.cos(time * 1.2) * (1 - k));
    span(cable, a, b);
    load.position.copy(b);
    load.rotation.y = 0.5 * Math.sin(time * 0.5);
    load.visible = lift < 0.57 || lift > 0.9;

    // The bell rings the hour, and now and then between.
    const hour = Math.floor(clock.hour);
    if (rang < 0) rang = hour;
    if (toll.hourly && hour !== rang && time > 4) {
        toll.at = time;
        toll.count = 5;
    }
    rang = hour;
    const since = time - toll.at, ring = since < 13 ? Math.min(1, since / 1.5) * Math.min(1, (13 - since) / 4) : 0;
    swing.set(0, bellAt.ry, 0.62 * ring * Math.sin(since * 2.42));
    bell.quaternion.setFromEuler(swing);
    swing.set(0.09 * Math.sin(time * 1.35) + 0.05 * Math.sin(time * 2.1), inn.ry + Math.PI / 2, 0);
    sign.quaternion.setFromEuler(swing);
    swing.set(0.025 * Math.sin(time * 0.9), -JETTY.ry + 0.12 + 0.05 * Math.sin(time * 0.33), 0.03 * Math.sin(time * 1.25));
    boat.position.set(berth.x + 0.06 * Math.sin(time * 0.33), -0.13 + 0.02 * Math.sin(time * 1.05), berth.z);
    boat.quaternion.setFromEuler(swing);
    boat.localToWorld(a.set(1.69, 0.585, 0));
    slack(painter, post, a, 0.16);

    // Sparks and a flare in the coals at every blow; a tap on the bare anvil only rings. The bellows keep the fire breathing.
    const forged = moveOf("smith", "hammer"), now = smith.clock();
    for (const h of forged.hits) if (landed(h, now, forged.secs)) {
        strike();
        blow.at = time;
        blow.hard = 1;
        forge.heat = Math.min(1, forge.heat + 0.16);
    }
    for (const h of forged.taps) if (landed(h, now, forged.secs)) {
        blow.at = time;
        blow.hard = 0.35;
    }
    last = now;
    thread.visible = !angler.hidden && angler.current === "fish";
    if (thread.visible) {
        tip.getWorldPosition(a);
        b.set(float.x, 0.03, float.z);
        span(thread, a, b);
    }
    const air = breatheForge(dt);
    forge.heat += (air * 0.75 - forge.heat) * Math.min(1, dt * 2.4);
}
/** When the hammer last landed, for the sound. */
export const blow = { at: -9, hard: 1 };
void Object3D;

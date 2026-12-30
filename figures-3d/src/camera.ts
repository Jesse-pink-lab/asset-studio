// Three ways to look at the village: a filmed tour, free flight, and walking among the people.
import { Box3, Matrix4, PerspectiveCamera, Vector3 } from "three";
import { input } from "clay";
import { clock, setHour } from "./day";
import { lens } from "./render/pipeline";
import { groundHeight, walkHeight } from "./world/height";
import { BRIDGE, sites } from "./world/layout";
import { footprints } from "./world/walls";
import { roles } from "./life/folk";
import { trunks } from "./world/forest";
import { buildings } from "./world/town";
import { sendCart } from "./life/beasts";
import { toll } from "./life/things";
import { sky } from "./render/globals";

type Shot = { id: string; hour: number; to?: number; secs: number; a: number[]; b: number[]; fov: number[]; focus?: number; blur?: number; low?: boolean; cart?: boolean; bell?: boolean; who?: string; from?: number };
/**
 * Each shot runs from a to b, both (eye x,y,z, look x,y,z). In a `low` shot the heights are above the ground at the place looked at; `cart` sends the cart over
 * the bridge. With `who`, both points are measured from that person: x to their left, y up, z the way they face; `from` starts their movement at that second.
 */
export const shots: Shot[] = [
    { id: "dawn", hour: 6.75, to: 7.05, secs: 10, a: [10, 8.6, 62, -2, 5.6, 0], b: [3, 5.2, 50, -1.5, 5.0, 0], fov: [38, 34] },
    { id: "angler", hour: 8.2, secs: 8, who: "angler", from: 3.2, a: [2.9, 1.15, 2.7, -0.05, 0.42, 0.25], b: [2.1, 0.95, 2.35, -0.05, 0.45, 0.2], fov: [32, 29], focus: 3.4, blur: 0.4 },
    { id: "washer", hour: 8.9, secs: 7, who: "washer", from: 5.6, a: [2.3, 1.45, 2.3, -0.05, 0.66, 0.3], b: [1.8, 1.35, 2.6, -0.05, 0.68, 0.3], fov: [42, 38], focus: 2.9, blur: 0.3 },
    { id: "market", hour: 9.4, secs: 8, a: [38, 4.6, -3.5, 24, 2.6, -21], b: [30.2, 3.5, -7.6, 22, 2.4, -24], fov: [48, 46] },
    { id: "smith", hour: 10.6, secs: 13.2, who: "smith", from: 28.9, a: [1.75, 1.62, 2.95, -0.02, 1.08, 0.1], b: [1.25, 1.52, 2.7, 0.12, 1.08, 0.25], fov: [44, 38], focus: 3.0, blur: 0.25 },
    { id: "chopper", hour: 10.9, secs: 8, who: "chopper", from: 0.4, a: [2.6, 1.6, 3.3, 0.1, 0.98, 0.5], b: [2.0, 1.45, 3.6, 0.05, 1.0, 0.5], fov: [42, 39], focus: 3.7, blur: 0.25 },
    { id: "dairy", hour: 11.4, secs: 7.5, who: "dairy", from: 0.4, a: [1.5, 1.6, 2.5, 0.05, 0.95, 0.25], b: [0.9, 1.5, 2.6, 0.05, 0.98, 0.25], fov: [42, 38], focus: 2.6, blur: 0.35 },
    { id: "well", hour: 14.6, secs: 6, who: "well", from: 0.0, a: [2.5, 1.75, 1.0, 0, 1.05, 0.35], b: [2.2, 1.6, 1.5, 0, 1.05, 0.35], fov: [40, 38], focus: 2.4, blur: 0.3 },
    { id: "dance", hour: 15.2, secs: 7.5, who: "dance", from: 0.0, a: [3.0, 1.55, 2.7, 0.0, 0.62, 0.0], b: [2.0, 1.25, 3.2, 0.0, 0.64, 0.0], fov: [40, 37], focus: 3.7, blur: 0.25 },
    { id: "buyer", hour: 15.4, secs: 8, who: "buyer", from: 0.1, a: [1.0, 1.72, 1.85, -0.04, 1.14, 0.24], b: [0.7, 1.62, 1.9, -0.02, 1.16, 0.22], fov: [42, 38], focus: 2.0, blur: 0.4 },
    { id: "lute", hour: 15.9, secs: 8, who: "lute", from: 0.05, a: [-1.15, 0.95, 1.95, 0.02, 0.62, 0.1], b: [-0.55, 0.9, 1.75, 0.02, 0.64, 0.1], fov: [36, 33], focus: 1.95, blur: 0.45 },
    { id: "gardener", hour: 16.1, secs: 7, who: "gardener", from: 0.0, a: [-2.3, 1.7, 2.6, 0.0, 0.8, 0.3], b: [-1.7, 1.55, 2.9, 0.0, 0.82, 0.3], fov: [44, 40], focus: 3.1, blur: 0.25 },
    { id: "shepherd", hour: 16.4, secs: 7, who: "shepherd", from: 0.0, a: [-2.4, 1.7, 2.7, 0.35, 1.1, 0.0], b: [-1.7, 1.6, 3.0, 0.3, 1.12, 0.0], fov: [44, 41] },
    { id: "mower", hour: 16.7, secs: 7.5, who: "mower", from: 0.0, a: [4.2, 1.8, 3.4, 0.6, 0.75, -0.6], b: [3.4, 1.6, 3.9, 0.5, 0.8, -0.5], fov: [44, 41] },
    { id: "mill", hour: 17.2, secs: 7.5, a: [-3.5, 2.4, 14.5, -16, 3.2, 5.6], b: [-7.4, 1.7, 11.8, -16.4, 3.1, 5.2], fov: [40, 36] },
    { id: "cart", hour: 17.5, secs: 9, cart: true, a: [-1.2, 6.3, -33.6, -2.6, 3.7, -22], b: [6.2, 5.5, -32.0, 4.6, 3.7, -22], fov: [40, 37] },
    { id: "evening", hour: 18.2, to: 18.7, secs: 11, bell: true, a: [-1.5, 4.2, 44, 0, 4.8, -4], b: [5, 7.4, 55, -1, 6.4, -4], fov: [36, 38] },
    { id: "teller", hour: 19.7, to: 19.9, secs: 9.5, who: "teller", from: 0.2, a: [2.3, 1.6, 2.6, -0.1, 1.0, 0.8], b: [1.9, 1.5, 2.4, -0.1, 1.02, 0.75], fov: [44, 40], focus: 2.9, blur: 0.35 },
    { id: "inn", hour: 20.35, to: 20.7, secs: 8, a: [36, 7.0, -4, 23.5, 3.4, -25], b: [33, 5.6, -7.5, 23.0, 3.4, -25.5], fov: [46, 43] },
    { id: "night", hour: 21.6, secs: 9, a: [16, 11, 40, -4, 5, -6], b: [8, 14, 48, -3, 6, -8], fov: [40, 42] },
];
type Mode = "tour" | "fly" | "walk";
const eye = new Vector3(), look = new Vector3(), go = new Vector3();
let mode: Mode = "tour", shot = 0, at = 0, yaw = 0, pitch = 0, speed = 0, bob = 0, fall = 0;
const ease = (t: number): number => t * t * (3 - 2 * t);
/** The number of a shot by its name. */
export function shotOf(id: string): number { return shots.findIndex((s) => s.id === id); }
// Before the curtain rises every place of the tour is drawn once in the dark. Pictures and shapes are fetched when they are first seen, and at a cut that took up to
// a third of a second. It begins when everybody has arrived.
const ARRIVED = 17;
let rehearsal = 0;
/** Starts the film again from a given shot. */
export function film(from = 0): void {
    mode = "tour";
    rehearsal = 1e9;
    shot = from;
    at = 0;
}
/** Counts the steps of the one who walks. */
export function footfall(): number { return mode === "walk" ? Math.floor(bob * 2 / (2 * Math.PI) + 0.75) : 0; }
/** Is somebody walking about? */
export function onFoot(): boolean { return mode === "walk"; }
export const length = shots.reduce((n, s) => n + s.secs, 0);

// Walls to walk round, in each house's own frame, measured once by dev/walls.py.
type Wall = { inv: Matrix4; mat: Matrix4; box: Box3 };
export const walls: Wall[] = [];
for (const [id, o] of buildings) {
    const f = footprints[id];
    if (f === undefined) continue;
    o.updateMatrixWorld(true);
    walls.push({ inv: new Matrix4().copy(o.matrixWorld).invert(), mat: new Matrix4().copy(o.matrixWorld), box: new Box3(new Vector3(f[0], -2, f[2]), new Vector3(f[1], 6, f[3])) });
}
function keepOut(p: Vector3): void {
    for (const t of trunks) {
        const dx = p.x - t[0], dz = p.z - t[1], d = Math.hypot(dx, dz), r = t[2] + 0.28;
        if (d < r && d > 1e-4) {
            p.x += (dx / d) * (r - d);
            p.z += (dz / d) * (r - d);
        }
    }
    for (const w of walls) {
        const y = p.y;
        go.set(p.x, 0, p.z).applyMatrix4(w.inv);
        const b = w.box, r = 0.3;
        if (go.x > b.min.x - r && go.x < b.max.x + r && go.z > b.min.z - r && go.z < b.max.z + r) {
            const l = go.x - (b.min.x - r), rr = b.max.x + r - go.x, f = go.z - (b.min.z - r), k = b.max.z + r - go.z, m = Math.min(l, rr, f, k);
            if (m === l) go.x = b.min.x - r;
            else if (m === rr) go.x = b.max.x + r;
            else if (m === f) go.z = b.min.z - r;
            else go.z = b.max.z + r;
            go.applyMatrix4(w.mat);
            p.set(go.x, y, go.z);
        }
    }
}

function aim(camera: PerspectiveCamera): void {
    camera.rotation.order = "YXZ";
    camera.rotation.set(pitch, yaw, 0);
}
function take(camera: PerspectiveCamera, next: Mode): void {
    if (mode === "tour") {
        camera.getWorldDirection(look);
        yaw = Math.atan2(-look.x, -look.z);
        pitch = Math.asin(Math.max(-1, Math.min(1, look.y)));
        lens.enabled = false;
        camera.fov = 50;
    }
    if (next === "walk" && mode !== "walk") {
        // Step down onto dry land near where the view was.
        eye.copy(camera.position);
        if (groundHeight(eye.x, eye.z) < 0.25 && !(Math.abs(eye.z - BRIDGE.z) < 1.6)) eye.set(27, 0, -9);
        keepOut(eye);
        camera.position.set(eye.x, walkHeight(eye.x, eye.z) + 1.68, eye.z);
        camera.fov = 58;
    }
    mode = next;
}
const key = (k: "KeyW" | "KeyA" | "KeyS" | "KeyD" | "KeyQ" | "KeyE" | "ShiftLeft" | "KeyT" | "KeyR" | "ArrowUp" | "ArrowDown" | "ArrowLeft" | "ArrowRight"): number => (input.keyboard.isDown(k) ? 1 : 0);

export function steer(camera: PerspectiveCamera, dt: number): void {
    if (input.keyboard.justPressed("Digit1")) film();
    if (input.keyboard.justPressed("Digit2")) take(camera, "fly");
    if (input.keyboard.justPressed("Digit3")) take(camera, "walk");
    const moving = key("KeyW") + key("KeyA") + key("KeyS") + key("KeyD") + key("ArrowUp") + key("ArrowDown") + key("ArrowLeft") + key("ArrowRight") > 0;
    if (mode === "tour" && (moving || input.pointer.justPressed(0))) take(camera, "fly");
    // Time of day: hold T or R to run it on or back, letters for set hours, Space to let the day run by itself.
    const run = key("KeyT") - key("KeyR");
    if (run !== 0) setHour((clock.hour + run * dt * 1.6 + 24) % 24);
    const hour = input.keyboard.justPressed("KeyZ") ? 6.9 : input.keyboard.justPressed("KeyX") ? 12.5 : input.keyboard.justPressed("KeyC") ? 18.3 : input.keyboard.justPressed("KeyV") ? 20.4 : input.keyboard.justPressed("KeyB") ? 23.2 : -1;
    if (hour >= 0) {
        if (mode === "tour") take(camera, "fly");
        setHour(hour);
    }
    if (input.keyboard.justPressed("Space")) clock.speed = clock.speed === 0 ? 0.05 : 0;

    toll.hourly = mode !== "tour";
    if (mode === "tour") {
        const dark = rehearsal < ARRIVED + shots.length;
        if (dark) {
            shot = Math.max(0, rehearsal++ - ARRIVED);
            at = shots[shot].secs * 0.5;
        } else at += dt;
        while (at > shots[shot].secs) {
            at -= shots[shot].secs;
            shot = (shot + 1) % shots.length;
        }
        const s = shots[shot], t = at / s.secs, k = 0.25 * t + 0.75 * ease(t);
        setHour(s.hour + ((s.to ?? s.hour) - s.hour) * t);
        eye.set(s.a[0] + (s.b[0] - s.a[0]) * k, s.a[1] + (s.b[1] - s.a[1]) * k, s.a[2] + (s.b[2] - s.a[2]) * k);
        look.set(s.a[3] + (s.b[3] - s.a[3]) * k, s.a[4] + (s.b[4] - s.a[4]) * k, s.a[5] + (s.b[5] - s.a[5]) * k);
        const actor = s.who === undefined ? undefined : roles[s.who];
        if (actor !== undefined) {
            const h = actor.heading, c = Math.cos(h), n = Math.sin(h), q = actor.root.position;
            for (const v of [eye, look]) v.set(q.x + v.x * c + v.z * n, q.y + v.y, q.z - v.x * n + v.z * c);
            if (at < dt * 1.5 && s.from !== undefined) actor.seek(s.from);
        }
        if (s.low === true) {
            const g = groundHeight(s.b[3], s.b[5]);
            eye.y += g;
            look.y += g;
        }
        if (at < dt * 1.5) {
            if (s.cart === true) sendCart();
            if (s.bell === true) {
                toll.at = sky.uTime.value;
                toll.count = 5;
            }
        }
        eye.y = Math.max(eye.y, groundHeight(eye.x, eye.z) + (actor === undefined ? 0.6 : 0.35), 0.3);
        camera.position.copy(eye);
        camera.fov = s.fov[0] + (s.fov[1] - s.fov[0]) * k;
        camera.lookAt(look);
        lens.enabled = s.focus !== undefined;
        lens.focus = s.focus ?? 30;
        lens.aperture = s.blur ?? 0;
        // Straight cuts within an hour of the day; only a jump in time dips to black.
        const later = shots[(shot + 1) % shots.length].hour - (s.to ?? s.hour), earlier = s.hour - (shots[(shot + shots.length - 1) % shots.length].to ?? shots[(shot + shots.length - 1) % shots.length].hour);
        lens.fade = dark ? 0 : Math.min(1, Math.abs(earlier) > 1.5 || shot === 0 ? (at + dt) / 0.4 : 1, Math.abs(later) > 1.5 ? (s.secs - at) / 0.4 : 1);
        if (dark && rehearsal === ARRIVED + shots.length) shot = at = 0;
        return;
    }
    lens.fade = 1;
    if (input.pointer.justPressed(0) && !input.pointer.locked) input.pointer.lock();
    if (input.keyboard.justPressed("Escape") && input.pointer.locked) input.pointer.unlock();
    if (input.pointer.locked) {
        const f = 0.0021 * (camera.fov / 55);
        yaw -= input.pointer.movementX * f;
        pitch = Math.max(-1.5, Math.min(1.5, pitch - input.pointer.movementY * f));
    }
    if (input.pointer.wheelDeltaY !== 0) camera.fov = Math.max(14, Math.min(75, camera.fov * (1 + input.pointer.wheelDeltaY * 0.0008)));
    const fwd = key("KeyW") + key("ArrowUp") - key("KeyS") - key("ArrowDown"), side = key("KeyD") + key("ArrowRight") - key("KeyA") - key("ArrowLeft"), fast = key("ShiftLeft");
    aim(camera);
    if (mode === "fly") {
        const want = (fwd !== 0 || side !== 0 || key("KeyE") + key("KeyQ") > 0 ? 1 : 0) * (fast ? 34 : 9);
        speed += (want - speed) * Math.min(1, dt * 6);
        go.set(side, 0, -fwd).applyQuaternion(camera.quaternion);
        go.y += key("KeyE") - key("KeyQ");
        if (go.lengthSq() > 0) camera.position.addScaledVector(go.normalize(), speed * dt);
        camera.position.y = Math.max(camera.position.y, groundHeight(camera.position.x, camera.position.z) + 0.4, 0.35);
        return;
    }
    const want = (fwd !== 0 || side !== 0 ? 1 : 0) * (fast ? 5.2 : 2.1);
    speed += (want - speed) * Math.min(1, dt * 9);
    go.set(-Math.sin(yaw) * fwd + Math.cos(yaw) * side, 0, -Math.cos(yaw) * fwd - Math.sin(yaw) * side);
    eye.copy(camera.position);
    if (go.lengthSq() > 0) {
        go.normalize();
        const nx = eye.x + go.x * speed * dt, nz = eye.z + go.z * speed * dt;
        // Wading is allowed to the knee; the bridge carries you over the rest.
        if (walkHeight(nx, nz) > -0.45) eye.set(nx, eye.y, nz);
        else if (walkHeight(nx, eye.z) > -0.45) eye.x = nx;
        else if (walkHeight(eye.x, nz) > -0.45) eye.z = nz;
        bob += speed * dt * 3.1;
    }
    keepOut(eye);
    const y = walkHeight(eye.x, eye.z) + 1.68 + Math.sin(bob * 2) * 0.012 * Math.min(1, speed);
    fall += (y - camera.position.y) * Math.min(1, dt * 14) - fall;
    camera.position.set(eye.x, camera.position.y + fall, eye.z);
}

// Watches the village while it runs, not its clips: where everybody who gets about really has their joints, feet and heels, and how high the ground is under them.
//   clay run dev/live.ts --headless --size 320x180 --fixed-fps 60 --frames 14700          240 seconds, 30 looks a second
// writes .agents/live/N.json (ten seconds each); dev/live.py reads them and says what is wrong. With dev/live_cuts.json it films the moments listed there instead (dev/live_film.py).
import { mkdirSync, writeFileSync } from "node:fs";
import { Object3D, PerspectiveCamera, Quaternion, Vector3 } from "three";
import { camera, play } from "../main";
import { setHour, clock } from "../src/day";
import { Actor } from "../src/life/actor";
import { people } from "../src/life/folk";
import { clear } from "../src/life/ways";
import { lens } from "../src/render/pipeline";
import { walkHeight } from "../src/world/height";
import cuts from "./live_cuts.json";

type Cut = { who: number; from: number; to: number };
const film: Cut[] = cuts.cuts.filter((c: Cut): boolean => c.to > c.from), JOINTS = ["hips", "spine", "chest", "chest2", "neck", "head", "armL", "armR", "foreL", "foreR", "handL", "handR", "thighL", "thighR", "shinL", "shinR", "footL", "footR", "toeL", "toeR"], TURNS = ["hips", "chest2", "head", "armL", "armR", "foreL", "foreR", "handL", "handR"];
const SETTLE = 300, EVERY = 2, CHUNK = 300, HEEL = new Vector3(0, -0.079, -0.05), BALL = new Vector3(0, -0.016, 0.03);
play.camera = false;
lens.fade = 1;
clock.speed = 0;
setHour(10);
if (film.length === 0) {
    camera.position.set(8, 60, 40);
    camera.lookAt(8, 0, -10);
    lens.enabled = false;
    mkdirSync(".agents/live", { recursive: true });
}

type Body = { actor: Actor; bones: Object3D[]; turns: Object3D[]; feet: [Object3D, Vector3][] };
const bodies: Body[] = [], v = new Vector3(), q = new Quaternion(), mm = (x: number): number => Math.round(x * 10000) / 10;
let frame = 0, rows: number[][] = [], part = 0;
function begin(): void {
    // Whoever has moved since the start gets about; the others stay at their work.
    for (const a of people) {
        if (!a.awake) continue;
        bodies.push({ actor: a, bones: JOINTS.map((n) => a.bone(n)), turns: TURNS.map((n) => a.bone(n)), feet: [[a.bone("footL"), HEEL], [a.bone("toeL"), BALL], [a.bone("footR"), HEEL], [a.bone("toeR"), BALL]] });
    }
    writeFileSync(".agents/live/who.json", JSON.stringify({ joints: JOINTS, turns: TURNS, who: bodies.map((b) => b.actor.kind), index: bodies.map((b) => people.indexOf(b.actor)) }));
}
const seen = new Map<Actor, [number, number, number]>(), still = new Set<Actor>();
function look(): void {
    for (let i = 0; i < bodies.length; i++) {
        const b = bodies[i], a = b.actor, was = seen.get(a);
        // Those at their work are left out after a while: nothing about them changes between their clip and the village.
        if (was === undefined) seen.set(a, [a.x, a.z, a.heading]);
        else if (frame === SETTLE + 1800 && Math.hypot(a.x - was[0], a.z - was[1]) < 0.02) still.add(a);
        if (still.has(a) || a.hidden) continue;
        const r: number[] = [frame, i, mm(a.x), mm(a.z), mm(a.heading), Math.round(a.drive * 1000), a.speed * 1000, names(a.current)];
        for (const o of b.bones) { o.getWorldPosition(v); r.push(mm(v.x), mm(v.y), mm(v.z)); }
        for (const o of b.turns) { o.getWorldQuaternion(q); r.push(Math.round(q.x * 10000), Math.round(q.y * 10000), Math.round(q.z * 10000), Math.round(q.w * 10000)); }
        for (const [o, at] of b.feet) { v.copy(at); o.localToWorld(v); r.push(mm(v.x), mm(v.y), mm(v.z), mm(walkHeight(v.x, v.z))); }
        rows.push(r);
    }
}
const clips: string[] = [];
function names(n: string): number { let k = clips.indexOf(n); if (k < 0) k = clips.push(n) - 1; return k; }

// ---- Filming ---------------------------------------------------------------------------------------------------------
let shot = -1;
const eye = new Vector3(), aim = new Vector3(), wide = new Vector3();
function follow(cam: PerspectiveCamera, t: number): void {
    const k = film.findIndex((c) => t >= c.from && t < c.to);
    if (k < 0) return;
    const a = people[film[k].who];
    if (k !== shot) {
        shot = k;
        // From the side that has the clearest view, a little in front of the person, low enough to see the feet.
        let best = -1, way = 0;
        for (let i = 0; i < 16; i++) {
            const h = (i / 16) * Math.PI * 2, d = clear(a.x, a.z, a.x + Math.sin(h) * 5.2, a.z + Math.cos(h) * 5.2, 0.25), aside = Math.abs(Math.sin(h - a.heading)), score = d + 0.35 * aside + 0.1 * Math.cos(h - a.heading);
            if (score > best) { best = score; way = h; }
        }
        wide.set(Math.sin(way) * 4.4, 0, Math.cos(way) * 4.4);
        aim.set(a.x, walkHeight(a.x, a.z) + 0.8, a.z);
    }
    v.set(a.x, walkHeight(a.x, a.z) + 0.8, a.z);
    aim.lerp(v, 0.06);
    eye.set(aim.x + wide.x, 0, aim.z + wide.z);
    eye.y = Math.max(walkHeight(eye.x, eye.z) + 0.5, aim.y + 0.35);
    cam.position.copy(eye);
    cam.lookAt(aim);
    cam.fov = 28;
}
// The game itself runs by its own update and lateUpdate.
export function update(): void {
    frame++;
    if (film.length > 0) follow(camera, (frame - SETTLE) / 60);
}
export function lateUpdate(): void {
    if (film.length > 0) return;
    if (frame === SETTLE) begin();
    if (frame < SETTLE || frame % EVERY !== 0) return;
    look();
    if (rows.length > 0 && (frame - SETTLE) % (CHUNK * EVERY) === 0) {
        writeFileSync(`.agents/live/${part++}.json`, JSON.stringify({ clips, rows }));
        rows = [];
    }
}

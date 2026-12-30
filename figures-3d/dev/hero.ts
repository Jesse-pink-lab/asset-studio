// One villager in the village, by a fixed row of shots: turned round slowly, face, neck, cuff, belt, then ten seconds of walking. dev/hero.py runs it once for each model
// (what to show stands in dev/hero.json) and puts the two films side by side: same place, same light, same movement, same camera.
//   clay run dev/hero.ts --headless --size 960x1080 --fixed-fps 60 --wait-for-assets 1 --frames N --capture-video X.mp4        the first 300 pictures settle the village
// The village itself is there without its people and animals: the engine holds 2 GB of models and pictures, they fill it, and a new model would not go in beside them.
import { AnimationAction, AnimationMixer, Mesh, Object3D, PerspectiveCamera, SkinnedMesh, Vector3 } from "three";
import { assets, renderer, scene, time } from "clay";
import { settle } from "../src/start";
import { clock, mood, setHour } from "../src/day";
import { sky } from "../src/render/globals";
import { drawFrame, lens } from "../src/render/pipeline";
import "../src/world/town";
import { water } from "../src/world/water";
import { turnMill } from "../src/world/millworks";
import { burnLamps } from "../src/world/lamps";
import { tendForest } from "../src/world/forest";
import { tendMeadow } from "../src/world/meadow";
import { drift } from "../src/life/air";
import { FARMER, Mien } from "../src/life/mien";
import { shine } from "../src/life/shine";
import { walkHeight } from "../src/world/height";
import spec from "./hero.json";

type Shot = { name: string; secs: number; clip: string; joint: string; up: number; ahead: number; aside: number; from: number[]; to: number[]; turn: number[] };
// from, to: angle (degrees from straight ahead of him, to his left), distance, height above what is looked at, lens; turn: how he is turned at the beginning and the end
const shots: Shot[] = spec.shots, SETTLE = 300;
renderer.shadowMap.enabled = true;
const camera = new PerspectiveCamera(27, 960 / 1080, 0.05, 2400);
camera.position.set(4, 5.4, 52);
scene.add(camera);
renderer.camera = camera;
lens.fade = 1;
clock.speed = 0;
setHour(spec.hour);
mood.uExposure.value *= spec.open;
const clips = new Map<string, AnimationAction>(), sets: [Mesh, string][] = [];
let root: Object3D | undefined, mien: Mien | undefined, old: Mesh | undefined, size = 1, playing = "", frame = 0, shot = -1, blink = 0;
async function begin(): Promise<void> {
    const m = await assets.loadGltfAsync(spec.model), o: Object3D = m.scene.clone();
    o.traverse((q: Object3D): void => {
        q.castShadow = q.receiveShadow = true;
        if (q instanceof SkinnedMesh) q.frustumCulled = false;
        if (q instanceof Mesh && q.name === "skin" && q.morphTargetDictionary.has("talk")) old = q;
        for (const k of ["wear_", "skirt_"]) if (q instanceof Mesh && q.name.startsWith(k)) sets.push([q, q.name.slice(k.length)]);
    });
    shine(o);
    scene.add(o);
    const mix = new AnimationMixer(o);
    for (const c of m.animations) clips.set(c.name, mix.clipAction(c));
    size = o.getObjectByName("figure")?.scale.x ?? 1;
    if (o.getObjectByName("eyeL") !== undefined) mien = new Mien(o, FARMER, 11);
    root = o;
}
begin().catch((e: unknown): void => console.log(`the model did not load: ${String(e)}`));
function show(clip: string): void {
    if (clip === playing) return;
    clips.get(playing)?.stop();
    const a = clips.get(clip);
    if (a === undefined) throw new Error("no movement " + clip);
    a.reset().play();
    playing = clip;
    for (const [m, c] of sets) m.visible = c === clip;
}
const at = new Vector3(), aim = new Vector3(), was = new Vector3(), eye = new Vector3(), smooth = (u: number): number => u * u * (3 - 2 * u);
let heading = 0, gone = 0;
export function update(): void {
    frame++;
    settle(200);
    sky.uTime.value = time.elapsed;
    turnMill(1 / 60, time.elapsed);
    burnLamps(time.elapsed);
    if (root === undefined) return;
    let t = Math.max(0, frame - SETTLE) / 60, k = 0;
    while (k < shots.length - 1 && t >= shots[k].secs) t -= shots[k++].secs;
    const s = shots[k], u = Math.min(1, t / s.secs), fresh = k !== shot;
    shot = k;
    show(s.clip);
    heading = spec.heading + ((s.turn[0] + (s.turn[1] - s.turn[0]) * u) * Math.PI) / 180;
    // He turns about himself, not about the place where the recording began; walking, he goes on along his way.
    const h = root.getObjectByName("hips")!.position, c = Math.cos(heading), n = Math.sin(heading), walks = s.clip === "walk", hx = walks ? 0 : h.x * size, hz = walks ? 0 : h.z * size;
    if (fresh) gone = 0;
    else if (walks) gone += spec.speed / 60;
    const x = spec.at[0] + n * gone, z = spec.at[1] + c * gone;
    root.position.set(x - (c * hx + n * hz), walkHeight(x, z), z - (c * hz - n * hx));
    root.rotation.y = heading;
    root.updateMatrixWorld(true);
    const j = root.getObjectByName(s.joint)!;
    j.getWorldPosition(at);
    if (s.joint === "hips" && walks) at.set(x, root.position.y + h.y * size, z);      // the camera goes evenly, it does not bob with him
    at.x += n * s.ahead + c * s.aside;
    at.z += c * s.ahead - n * s.aside;
    at.y += s.up;
    if (fresh) aim.copy(at);
    else if (walks) { aim.x += at.x - was.x; aim.z += at.z - was.z; aim.y += (at.y - aim.y) * 0.05; }
    else aim.lerp(at, 0.05);
    was.copy(at);
    const e = smooth(u), v = (i: number): number => s.from[i] + (s.to[i] - s.from[i]) * e, a = (walks || s.turn[0] === s.turn[1] ? heading : spec.heading) + (v(0) * Math.PI) / 180, d = v(1);
    camera.position.set(aim.x + Math.sin(a) * d, aim.y + v(2), aim.z + Math.cos(a) * d);
    camera.position.y = Math.max(camera.position.y, walkHeight(camera.position.x, camera.position.z) + 0.25);
    camera.lookAt(aim);
    camera.fov = v(3);
    camera.updateProjectionMatrix();
}
const forward = new Vector3();
export function lateUpdate(): void {
    live();
    camera.getWorldPosition(eye);
    camera.getWorldDirection(forward);
    drift(eye);
    tendForest(eye, camera.fov);
    tendMeadow(eye, forward);
    lens.steady = true;
    drawFrame(camera, 1, water);
}
function live(): void {
    if (root === undefined || playing === "") return;
    const now = clips.get(playing)!.time;
    camera.getWorldPosition(eye);
    if (mien !== undefined) mien.tick(1 / 60, playing, now, heading, { faces: [], player: shots[shot].joint === "head" ? eye : undefined });
    else if (old !== undefined) {
        // As he is in the village: he blinks, and his mouth rests.
        blink = (blink + 1 / 60) % 3.7;
        const d = old.morphTargetDictionary, f = old.morphTargetInfluences;
        f[d.get("blink")!] = blink < 0.16 ? Math.sin((blink / 0.16) * Math.PI) : 0;
        f[d.get("smile")!] = 0.15;
        f[d.get("brow")!] = 0.12;
    }
}

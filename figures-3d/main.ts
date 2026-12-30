// A medieval settlement at work: watermill, market, smithy, fields, livestock and the river between them.
import { PerspectiveCamera, Vector3 } from "three";
import { renderer, scene, time } from "clay";
import { settle } from "./src/start";
import { setHour, clock } from "./src/day";
import { sky } from "./src/render/globals";
import { drawFrame, lens } from "./src/render/pipeline";
import "./src/world/town";
import { water } from "./src/world/water";
import { turnMill } from "./src/world/millworks";
import { burnLamps } from "./src/world/lamps";
import { tendForest } from "./src/world/forest";
import { tendMeadow } from "./src/world/meadow";
import { faceFolk, liveFolk, people } from "./src/life/folk";
import { liveBeasts } from "./src/life/beasts";
import { liveHarvest } from "./src/life/harvest";
import { drift } from "./src/life/air";
import { moveThings } from "./src/life/things";
import { onFoot, steer } from "./src/camera";
import { followThings, pushThings, reach } from "./src/life/loose";
import { ears, hear } from "./src/sound";

renderer.shadowMap.enabled = true;
export const camera = new PerspectiveCamera(36, 16 / 9, 0.12, 2400);
camera.position.set(4, 5.4, 52);
camera.lookAt(-1, 5.2, 0);
scene.add(camera);
renderer.camera = camera;
ears(camera);
/** Tests and still pictures place the camera themselves. */
export const play = { camera: true, scale: 1 };

const eye = new Vector3(), forward = new Vector3();
/** How large somebody has to be in the picture for the pace of their shadow to be seen: metres away, times the half width of the view (18 m with an ordinary lens). */
const NEAR = 6.5;
let beat = 1 / 60;
export function update(dt: number): void {
    beat = dt;
    settle(200);
    sky.uTime.value = time.elapsed;
    if (clock.speed !== 0) setHour((clock.hour + dt * clock.speed) % 24);
    if (play.camera) {
        steer(camera, dt);
        reach(camera);
    }
    turnMill(dt, time.elapsed);
    burnLamps(time.elapsed);
    camera.getWorldPosition(eye);
    camera.getWorldDirection(forward);
    liveFolk(dt, eye, forward);
    liveHarvest(dt);
    liveBeasts(dt, eye, onFoot());
    moveThings(dt, time.elapsed);
    followThings(dt);
    hear(eye, dt, time.elapsed);
}
export function fixedUpdate(dt: number): void { pushThings(dt, camera); }
export function lateUpdate(): void {
    camera.getWorldPosition(eye);
    camera.getWorldDirection(forward);
    faceFolk(beat, eye);
    drift(eye);
    tendForest(eye, camera.fov);
    tendMeadow(eye, forward);
    const wide = Math.tan((camera.fov * Math.PI) / 360);
    lens.steady = people.some((a) => a.awake && a.root.position.distanceTo(eye) * wide < NEAR);
    drawFrame(camera, play.scale, water);
}

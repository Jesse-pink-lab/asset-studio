// The storyteller's face in the running village, from close by, as it was or with eyes that look (the difference is the model: .agents/before/face/farmer2.glb has none).
//   clay run dev/face_village.ts --headless --size 960x1080 --fixed-fps 60 --wait-for-assets 1 --frames 2520 --capture-video X.mp4        the first 300 pictures settle the village
import { writeFileSync } from "node:fs";
import { Vector3 } from "three";
import { camera, play } from "../main";
import { setHour, clock, mood } from "../src/day";
import { people, roles } from "../src/life/folk";
import { lens } from "../src/render/pipeline";
import spec from "./face_village.json";

play.camera = false;
lens.fade = 1;
clock.speed = 0;
setHour(spec.hour);
// He sits in the shade: the aperture is opened for his face, the same for both films.
mood.uExposure.value *= spec.open;
const who = roles.teller, seen = new Vector3(), aim = new Vector3();
let frame = 0, blinks = 0, jumps = 0, wasShut = false, wasJump = false;
const spent: Record<string, number> = {}, rows: number[][] = [];
export function update(): void {
    frame++;
    if (!who.awake) return;
    // The start of his tale falls on the first picture of the film.
    if (frame === 300) who.seek(0);
    // One look at several hours of the day, to choose the light.
    if (spec.hours[0] >= 0 && frame >= 300 && (frame - 300) % 40 === 0) setHour(spec.hours[Math.min(spec.hours.length - 1, (frame - 300) / 40)]);
    who.bone("head").getWorldPosition(seen);
    seen.y += 0.09;
    if (frame <= 300) aim.copy(seen);
    aim.lerp(seen, 0.035);
    const a = who.heading + (spec.angle * Math.PI) / 180;
    camera.position.set(aim.x + Math.sin(a) * spec.dist, aim.y + spec.rise, aim.z + Math.cos(a) * spec.dist);
    camera.lookAt(aim);
    camera.fov = spec.fov;
}
export function lateUpdate(): void {
    const m = who.mien;
    if (m === undefined || frame < 300) return;
    if (m.gaze.shut > 0.6 && !wasShut) blinks++;
    wasShut = m.gaze.shut > 0.6;
    if (m.gaze.jumping && !wasJump) jumps++;
    wasJump = m.gaze.jumping;
    spent[m.looking] = (spent[m.looking] ?? 0) + 1 / 60;
    rows.push([frame - 300, m.gaze.left.yaw, m.gaze.left.pitch, m.gaze.shut, m.gaze.jumping ? 1 : 0, ["face", "crowd", "hand", "air", "player"].indexOf(m.looking), m.gaze.headYaw, m.gaze.headPitch].map((v) => Math.round(v * 100) / 100));
    if (frame === 2500) writeFileSync(".agents/face/village_gaze.json", JSON.stringify(rows));
    if ((frame - 300) % 1100 === 0 && frame > 300) console.log(`after ${((frame - 300) / 60).toFixed(0)} s: ${blinks} blinks, ${jumps} jumps of the eyes; looked at ${Object.entries(spent).map(([k, v]) => k + " " + (v ?? 0).toFixed(1)).join(", ")} s; ${people.length} people`);
}

// clay test dev/houses.ts --size 1600x900 -- "hour,site,x,y,z,tx,ty,tz,fov" ... : the buildings alone, without people, trees or grass.
// Eye and target are in the building's own frame (front = +Z, y = 0 at its ground). Site "w" means world coordinates.
import { PerspectiveCamera, Vector3 } from "three";
import { process, renderer, scene, time } from "clay";
import type { Page } from "clay/test";
import { setHour } from "../src/day";
import { sky } from "../src/render/globals";
import { drawFrame, lens } from "../src/render/pipeline";
import "../src/world/town";
import { site } from "../src/world/layout";
import { siteHeight } from "../src/world/height";
import { water } from "../src/world/water";
import { turnMill } from "../src/world/millworks";
import { burnLamps } from "../src/world/lamps";

renderer.shadowMap.enabled = true;
const camera = new PerspectiveCamera(36, 16 / 9, 0.08, 2400);
scene.add(camera);
renderer.camera = camera;

export function update(dt: number): void {
    sky.uTime.value = time.elapsed;
    turnMill(dt, time.elapsed);
    burnLamps(time.elapsed);
}
export function lateUpdate(): void { drawFrame(camera, 1, water); }

function place(id: string, x: number, y: number, z: number): Vector3 {
    if (id === "w") return new Vector3(x, y, z);
    const s = site(id), c = Math.cos(s.ry), n = Math.sin(s.ry);
    return new Vector3(s.x + x * c + z * n, siteHeight(id) + y, s.z - x * n + z * c);
}

export default async function houses(page: Page): Promise<void> {
    lens.fade = 1;
    lens.enabled = false;
    const args = process.argv.slice(2);
    await page.step(4);
    for (let i = 0; i < args.length; i++) {
        const q = args[i].split(","), n = q.map((k: string): number => Number(k));
        setHour(n[0]);
        camera.position.copy(place(q[1], n[2], n[3], n[4]));
        camera.lookAt(place(q[1], n[5], n[6], n[7]));
        camera.fov = n[8] ?? 40;
        await page.step(5);
        await page.screenshot({ path: `${i}.png` });
    }
}

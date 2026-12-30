// clay test dev/shot.ts -- "hour,x,y,z,tx,ty,tz,fov[,focus,aperture]" ... : one PNG per view of the finished scene.
import { process } from "clay";
import type { Page } from "clay/test";
import { camera, play } from "../main";
import { setHour } from "../src/day";
import { lens } from "../src/render/pipeline";

export default async function shot(page: Page): Promise<void> {
    play.camera = false;
    lens.fade = 1;
    const args = process.argv.slice(2);
    await page.step(30);
    for (let i = 0; i < args.length; i++) {
        const v = args[i].split(",").map((q: string): number => Number(q));
        setHour(v[0]);
        camera.position.set(v[1], v[2], v[3]);
        camera.lookAt(v[4], v[5], v[6]);
        camera.fov = v[7] ?? 36;
        lens.enabled = v.length > 9;
        lens.focus = v[8] ?? 30;
        lens.aperture = v[9] ?? 0;
        await page.step(10);
        await page.screenshot({ path: `${i}.png` });
    }
}

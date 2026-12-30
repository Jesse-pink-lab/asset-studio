// clay test dev/top.ts -- "hour,x,z,height" ... : looks straight down on a place; north (-z) is up. At 50 degrees the picture shows about 0.93 x height from top to bottom.
import { process } from "clay";
import type { Page } from "clay/test";
import { camera, play } from "../main";
import { setHour } from "../src/day";
import { lens } from "../src/render/pipeline";
import { walkHeight } from "../src/world/height";

export default async function top(page: Page): Promise<void> {
    play.camera = false;
    lens.fade = 1;
    lens.enabled = false;
    const args = process.argv.slice(2);
    await page.step(20);
    for (let i = 0; i < args.length; i++) {
        const v = args[i].split(",").map((q: string): number => Number(q));
        setHour(v[0]);
        camera.position.set(v[1], walkHeight(v[1], v[2]) + v[3], v[2]);
        camera.up.set(0, 0, -1);
        camera.lookAt(v[1], 0, v[2]);
        camera.fov = 50;
        await page.step(20);
        await page.screenshot({ path: `${i}.png` });
    }
}

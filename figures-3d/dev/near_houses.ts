// clay test dev/near.ts -- "hour,x,z,azimuth,distance,height,fov[,seconds]" ... : looks at a spot on the ground from around it.
import { process } from "clay";
import type { Page } from "clay/test";
import { camera, play } from "../main";
import { setHour } from "../src/day";
import { lens } from "../src/render/pipeline";
import { walkHeight } from "../src/world/height";

export default async function near(page: Page): Promise<void> {
    play.camera = false;
    lens.fade = 1;
    const args = process.argv.slice(2);
    await page.step(20);
    for (let i = 0; i < args.length; i++) {
        const v = args[i].split(",").map((q: string): number => Number(q));
        setHour(v[0]);
        const a = (v[3] * Math.PI) / 180, y = walkHeight(v[1], v[2]) + v[5];
        camera.position.set(v[1] + Math.sin(a) * v[4], y + v[4] * 0.1, v[2] + Math.cos(a) * v[4]);
        camera.lookAt(v[1], y, v[2]);
        camera.fov = v[6];
        lens.enabled = false;
        await page.step(Math.max(8, Math.round((v[7] ?? 0) * 60)));
        await page.screenshot({ path: `${i}.png` });
    }
}

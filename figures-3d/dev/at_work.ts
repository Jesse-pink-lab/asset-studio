// clay test dev/at_work.ts -- ROLE HOUR "azimuth,distance,height,fov" SECOND ... : one villager in the village at given seconds of the movement they are in, seen from round about them.
import { process } from "clay";
import type { Page } from "clay/test";
import { camera, play } from "../main";
import { setHour } from "../src/day";
import { chopper, roles, smith } from "../src/life/folk";
import { lens } from "../src/render/pipeline";

export default async function atWork(page: Page): Promise<void> {
    play.camera = false;
    lens.fade = 1;
    const args = process.argv.slice(2), who = args[0] === "smith" ? smith : args[0] === "chopper" ? chopper : roles[args[0]], v = args[2].split(",").map((q: string): number => Number(q));
    setHour(Number(args[1]));
    await page.step(40);
    for (let i = 3; i < args.length; i++) {
        who.seek(Math.max(0, Number(args[i]) - 1));
        await page.step(60);
        const a = (v[0] * Math.PI) / 180 + who.heading, y = who.root.position.y + v[2];
        camera.position.set(who.x + Math.sin(a) * v[1], y + v[1] * 0.12, who.z + Math.cos(a) * v[1]);
        camera.lookAt(who.x, y, who.z);
        camera.fov = v[3];
        lens.enabled = false;
        await page.step(2);
        await page.screenshot({ path: `${i - 3}.png` });
    }
}

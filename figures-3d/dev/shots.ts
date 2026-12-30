// clay test dev/shots.ts -- [N ...] : three moments of each shot of the tour.
import { process } from "clay";
import type { Page } from "clay/test";
import { play } from "../main";
import { film, shotOf, shots } from "../src/camera";
export default async function look(page: Page): Promise<void> {
    const want = process.argv.slice(2).map((q: string): number => (Number.isNaN(Number(q)) ? shotOf(q) : Number(q)));
    await page.step(40);
    for (let i = 0; i < shots.length; i++) {
        if (want.length > 0 && !want.includes(i)) continue;
        play.camera = true;
        film(i);
        for (let k = 0; k < 3; k++) {
            await page.step(Math.round(shots[i].secs * 60 * (k === 0 ? 0.12 : 0.36)));
            await page.screenshot({ path: `${shots[i].id}_${k}.png` });
        }
    }
}

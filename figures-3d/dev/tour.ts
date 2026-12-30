// clay test dev/tour.ts -- [FIRST LAST] : two stills from every shot of the filmed tour, near its start and end.
import { process } from "clay";
import type { Page } from "clay/test";
import "../main";
import { film, shots } from "../src/camera";

export default async function tour(page: Page): Promise<void> {
    const a = process.argv.slice(2), first = Number(a[0] ?? "0"), last = Number(a[1] ?? String(shots.length - 1));
    for (let i = first; i <= last; i++) {
        film(i);
        await page.step(66);
        await page.screenshot({ path: `${i}a.png` });
        await page.step(Math.round(shots[i].secs * 60) - 66 - 40);
        await page.screenshot({ path: `${i}b.png` });
    }
}

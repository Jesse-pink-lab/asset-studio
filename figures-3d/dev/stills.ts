// clay test dev/stills.ts --size 2560x1440 --out captures -- [NAME ...] : the finished pictures.
import { process } from "clay";
import type { Page } from "clay/test";
import { camera, play } from "../main";
import { film, shotOf } from "../src/camera";
import { setHour } from "../src/day";
import { roles } from "../src/life/folk";
import { lens } from "../src/render/pipeline";
import { walkHeight } from "../src/world/height";

/** Either a moment in a tour shot, or a free view. With `up`, heights are above the ground at the place looked at. */
type Still = { name: string; shot?: string; at?: number; hour?: number; view?: number[]; up?: boolean; focus?: number; blur?: number; wait?: number; who?: string; from?: number };
const list: Still[] = [
    { name: "01-overview-evening", hour: 18.3, view: [4, 5.4, 52, -1, 5.2, 0, 36], wait: 1 },
    { name: "02-overview-dawn", hour: 7.0, view: [8, 14, 48, -3, 6, -8, 42], wait: 1 },
    { name: "03-market", hour: 17.2, view: [30.5, 3.6, -6.5, 22.5, 2.6, -24, 52], wait: 1 },
    { name: "04-maid-at-the-stall", shot: "buyer", at: 4.4 },
    { name: "05-lute-player", shot: "lute", at: 4.2 },
    { name: "06-smith", shot: "smith", at: 10.03 },
    { name: "07-woodcutter", shot: "chopper", at: 3.15 },
    { name: "08-well", shot: "well", at: 3 },
    { name: "09-mowers", shot: "mower", at: 2.2 },
    { name: "10-shepherd", shot: "shepherd", at: 4 },
    { name: "11-watermill", shot: "mill", at: 6 },
    { name: "12-horse-and-cart", shot: "cart", at: 5.0 },
    { name: "13-angler", shot: "angler", at: 7.4 },
    { name: "14-tales-at-the-inn", shot: "teller", at: 4 },
    { name: "15-inn-at-dusk", shot: "inn", at: 5 },
    { name: "16-night", shot: "night", at: 6 },
    { name: "21-smith-at-the-bellows", shot: "smith", at: 1.9 },
    { name: "18-dairywoman", shot: "dairy", at: 4 },
    { name: "19-washerwoman", shot: "washer", at: 3.5 },
    { name: "20-gardener", shot: "gardener", at: 4 },
    { name: "17-portrait-goodwife", hour: 15, up: true, view: [-31.95, 1.62, -3.9, -30.6, 1.47, -4.4, 24], focus: 1.45, blur: 0.45, wait: 0.5, who: "gossip", from: 0.6 },
];
export default async function stills(page: Page): Promise<void> {
    const want = process.argv.slice(2);
    await page.step(30);
    for (const s of list) {
        if (want.length > 0 && !want.some((w) => s.name.includes(w))) continue;
        if (s.shot !== undefined) {
            play.camera = true;
            film(shotOf(s.shot));
            await page.step(Math.round((s.at ?? 3) * 60));
        } else if (s.view !== undefined) {
            play.camera = false;
            const v = s.view, g = s.up === true ? walkHeight(v[3], v[5]) : 0;
            setHour(s.hour ?? 12);
            camera.position.set(v[0], v[1] + g, v[2]);
            camera.lookAt(v[3], v[4] + g, v[5]);
            camera.fov = v[6];
            lens.fade = 1;
            lens.enabled = s.focus !== undefined;
            lens.focus = s.focus ?? 30;
            lens.aperture = s.blur ?? 0;
            // Whoever is portrayed is caught at a chosen moment.
            if (s.who !== undefined) roles[s.who].seek(s.from ?? 0);
            await page.step(Math.max(10, Math.round((s.wait ?? 0) * 60)));
        }
        await page.screenshot({ path: `${s.name}.png` });
    }
}

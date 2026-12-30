// clay test dev/clash.ts : which loose thing or person starts inside something else.
import type { Page } from "clay/test";
import { play } from "../main";
import { lens } from "../src/render/pipeline";
import { probe } from "../src/life/loose";

export default async function clash(page: Page): Promise<void> {
    play.camera = false;
    lens.fade = 1;
    await page.step(60);
    for (const q of probe.clashes()) console.log("  " + q);
}

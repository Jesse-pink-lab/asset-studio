// clay test dev/who.ts : numbers of the villagers, for dev/follow.json.
import type { Page } from "clay/test";
import "../main";
import { people } from "../src/life/folk";
export default async function who(page: Page): Promise<void> {
    await page.step(2);
    console.log(people.map((a, i) => `${i}:${a.current}@${a.x.toFixed(0)},${a.z.toFixed(0)}`).join(" "));
}

// clay test dev/twins.ts : do two people who look the same stand near each other? Watches the village at three times of day.
import type { Page } from "clay/test";
import { play } from "../main";
import { setHour } from "../src/day";
import { people } from "../src/life/folk";

export default async function twins(page: Page): Promise<void> {
    play.camera = false;
    const seen = new Map<string, { n: number; least: number; at: string }>();
    let looks = 0;
    await page.step(60);
    for (const hour of [9.5, 15, 19.5]) {
        setHour(hour);
        for (let k = 0; k < 14; k++) {
            await page.step(100);
            looks++;
            for (let i = 0; i < people.length; i++) for (let j = 0; j < i; j++) {
                const a = people[i], b = people[j];
                if (a.kind !== b.kind || a.hidden || b.hidden) continue;
                const d = Math.hypot(a.x - b.x, a.z - b.z);
                if (d > 11) continue;
                const key = `${a.kind}: ${[a.current, b.current].sort().join(" and ")}`, s = seen.get(key) ?? { n: 0, least: 99, at: "" };
                s.n++;
                if (d < s.least) { s.least = d; s.at = `${a.x.toFixed(0)}, ${a.z.toFixed(0)} at ${hour}`; }
                seen.set(key, s);
            }
        }
    }
    for (const [k, s] of seen) console.log(`${k}   ${Math.round((100 * s.n) / looks)}% of the time, as near as ${s.least.toFixed(1)} m, ${s.at}`);
    console.log(`${seen.size} pairs of doubles within 11 m`);
}

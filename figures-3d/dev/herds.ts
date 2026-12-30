// clay test dev/herds.ts [-- SECONDS] : do the animals keep out of things, houses and people? Watches every herd and names whoever stands in something.
import { process } from "clay";
import type { Page } from "clay/test";
import { Capsule, world } from "clay/physics";
import { play } from "../main";
import { bulks } from "../src/life/beasts";
import { people } from "../src/life/folk";
import { ground } from "../src/life/ways";

export default async function herds(page: Page): Promise<void> {
    play.camera = false;
    const secs = Number(process.argv[2] ?? "60"), seen = new Map<string, number>(), from = bulks.map((b): number[] => [b.actor.x, b.actor.z, 0]);
    await page.step(40);
    let looks = 0;
    for (let s = 0; s < secs * 2; s++) {
        await page.step(30);
        for (let i = 0; i < bulks.length; i++) {
            const b = bulks[i], a = b.actor, q = b.body.rotation(), t = b.body.translation();
            looks++;
            from[i][2] += Math.hypot(a.x - from[i][0], a.z - from[i][1]);
            from[i][0] = a.x;
            from[i][1] = a.z;
            if (a.kind === "horse") continue;
            // Its trunk, a little slimmer than it is, lying along its heading.
            const h = a.heading * 0.5, k = Math.SQRT1_2, turn = { x: k * Math.cos(h), y: k * Math.sin(h), z: -k * Math.sin(h), w: k * Math.cos(h) };
            void q;
            world.intersectionsWithShape(t, turn, new Capsule(b.radius * 0.5, b.radius * 0.6), (c) => {
                const p = c.translation(), who = people.find((w) => Math.hypot(w.x - p.x, w.z - p.z) < 0.02), beast = bulks.find((o) => o.body === c.parent());
                const name = `${a.kind} in ${beast !== undefined ? beast.actor.kind : who !== undefined ? who.kind : `something at ${p.x.toFixed(1)}, ${p.y.toFixed(1)}, ${p.z.toFixed(1)}`}`;
                seen.set(name, (seen.get(name) ?? 0) + 1);
                return true;
            }, undefined, undefined, undefined, b.body, (c) => !ground.includes(c));
        }
    }
    const rows = [...seen].sort((a, b) => b[1] - a[1]);
    console.log(`${looks} looks at ${bulks.length} animals in ${secs} s; ${rows.reduce((n, r) => n + r[1], 0)} times one stood in something`);
    for (const r of rows.slice(0, 24)) console.log(`  ${r[1]} x ${r[0]}`);
    console.log("walked, metres: " + bulks.map((b, i) => `${b.actor.kind} ${from[i][2].toFixed(1)}`).join(", "));
}

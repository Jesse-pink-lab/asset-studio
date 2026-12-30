// clay test dev/physics.ts : knocks, lifts, throws and breaks things, and says whether the loose world behaves.
import type { Page } from "clay/test";
import { Quaternion, Vector3 } from "three";
import { camera, play } from "../main";
import { setHour } from "../src/day";
import { lens } from "../src/render/pipeline";
import { probe } from "../src/life/loose";
import { walkHeight } from "../src/world/height";

export default async function physics(page: Page): Promise<void> {
    const say = (name: string, ok: boolean, more = ""): void => { console.log(`${ok ? "PASS" : "FAIL"} ${name} ${more}`); };
    const look = (x: number, y: number, z: number, tx: number, ty: number, tz: number, fov = 50): void => { camera.position.set(x, y, z); camera.lookAt(tx, ty, tz); camera.fov = fov; lens.enabled = false; };
    play.camera = false;
    lens.fade = 1;
    setHour(15.5);
    look(27.9, walkHeight(27.9, -6) + 1.9, -7.2, 27.7, walkHeight(27.7, -12) + 0.4, -12.2);
    await page.step(360);
    const lazy = probe.asleep(), all = probe.count();
    say("things settle and fall asleep", lazy > all * 0.9, `${lazy} of ${all}`);
    for (const q of probe.restless()) console.log("  " + q);
    say("nothing fell through the ground", probe.lowest() > -1.2, probe.lowest().toFixed(2));
    await page.screenshot({ path: "settled.png" });
    // A shove at the top crate of the pile and at a sack.
    const c = probe.find("crate", 27.95, -12.3)!, a = c.translation();
    c.applyImpulse({ x: 14, y: 12, z: 34 }, true);
    await page.step(16);
    await page.screenshot({ path: "shoved.png" });
    await page.step(120);
    const b = c.translation();
    say("a shoved crate flies and lands", Math.hypot(a.x - b.x, a.z - b.z) > 0.6 && Math.abs(b.y - walkHeight(b.x, b.z)) < 0.9, `${Math.hypot(a.x - b.x, a.z - b.z).toFixed(2)} m`);
    // Tip the tub at the fruit stall.
    const tub = (probe.find("apples", 20.2, -22.6) ?? probe.find("tub", 20.2, -22.6))!, t = tub.translation();
    look(t.x + 1.2, t.y + 1.3, t.z + 3.4, t.x + 0.3, t.y - 0.1, t.z, 46);
    tub.applyImpulseAtPoint({ x: 26, y: 8, z: 10 }, { x: t.x, y: t.y + 0.16, z: t.z }, true);
    await page.step(50);
    await page.screenshot({ path: "spilt.png" });
    // Sweep a pot off the stall.
    const pot = (probe.first("jug") ?? probe.first("pot1"))!, q = pot.translation();
    look(q.x + 0.9, q.y + 0.7, q.z + 2.6, q.x, q.y - 0.4, q.z, 46);
    pot.applyImpulse({ x: 2, y: 4, z: 9 }, true);
    await page.step(14);
    await page.screenshot({ path: "falling.png" });
    await page.step(40);
    say("a pot that falls off the counter breaks", probe.broken() > 0, `${probe.broken()} broken`);
    await page.screenshot({ path: "broken.png" });
    // Now by hand: walk up to the ball, lift it, throw it.
    play.camera = true;
    camera.position.set(17.2, 3, -15.5);      // within reach (2.4 m), and the children dance on the other side of it
    await page.keyboard.press("Digit3");
    await page.step(12);
    const ball = probe.first("ball")!, s = ball.translation(), face = new Quaternion(), to = new Vector3(s.x - camera.position.x, s.y - camera.position.y, s.z - camera.position.z).normalize();
    face.setFromUnitVectors(new Vector3(0, 0, -1), to);
    say("the ball lies in reach", Math.hypot(s.x - camera.position.x, s.z - camera.position.z) < 2.4, `${s.x.toFixed(1)}, ${s.z.toFixed(1)}`);
    probe.take(ball);
    await page.step(60);
    const up = ball.translation().y - walkHeight(camera.position.x, camera.position.z);
    say("lifting brings it to chest height", up > 0.9, up.toFixed(2) + " m");
    await page.screenshot({ path: "lifted.png" });
    probe.hurl(camera);
    await page.step(30);
    const r = ball.translation();
    say("throwing sends it off", Math.hypot(r.x - camera.position.x, r.z - camera.position.z) > 3, Math.hypot(r.x - camera.position.x, r.z - camera.position.z).toFixed(1) + " m");
}

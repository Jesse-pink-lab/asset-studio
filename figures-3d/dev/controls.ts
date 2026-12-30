// clay test dev/controls.ts : plays the keys and checks that each way of looking around does what the README says.
import type { Page } from "clay/test";
import { camera } from "../main";
import { clock } from "../src/day";
import { walkHeight } from "../src/world/height";

export default async function controls(page: Page): Promise<void> {
    const say = (name: string, ok: boolean, more = ""): void => { console.log(`${ok ? "PASS" : "FAIL"} ${name} ${more}`); };
    const at = (): number[] => [camera.position.x, camera.position.y, camera.position.z];
    const far = (a: number[], b: number[]): number => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
    await page.step(20);
    let p = at();
    await page.step(60);
    say("tour moves by itself", far(p, at()) > 0.2, far(p, at()).toFixed(2));
    await page.keyboard.press("Digit2");
    await page.step(3);
    p = at();
    await page.step(30);
    say("free flight holds still without keys", far(p, at()) < 0.01);
    await page.keyboard.down("KeyW");
    await page.step(60);
    await page.keyboard.up("KeyW");
    say("W flies forward", far(p, at()) > 4, far(p, at()).toFixed(2) + " m");
    await page.keyboard.press("KeyV");
    await page.step(2);
    say("V sets dusk", Math.abs(clock.hour - 20.4) < 0.05, clock.hour.toFixed(2));
    await page.keyboard.down("KeyR");
    await page.step(60);
    await page.keyboard.up("KeyR");
    say("R turns time back", clock.hour < 19.4, clock.hour.toFixed(2));
    await page.keyboard.press("Space");
    const h = clock.hour;
    await page.step(60);
    say("Space lets the day run", clock.hour > h + 0.02);
    await page.keyboard.press("Space");
    camera.position.set(24.5, 4, -20);
    await page.keyboard.press("Digit3");
    await page.step(10);
    say("walking puts eyes 1.68 m up", Math.abs(at()[1] - walkHeight(at()[0], at()[2]) - 1.68) < 0.06, (at()[1] - walkHeight(at()[0], at()[2])).toFixed(2));
    // Walk straight at the inn for ten seconds: the wall must stop us.
    camera.position.set(24.5, 4, -24);
    await page.keyboard.down("KeyW");
    await page.step(2);
    camera.rotation.set(0, 0, 0);
    await page.step(600);
    await page.keyboard.up("KeyW");
    const s = [24.5, -33];
    say("walls stop you", !(Math.abs(at()[0] - s[0]) < 4 && Math.abs(at()[2] - s[1]) < 2.4), at().map((q) => q.toFixed(1)).join(", "));
    await page.keyboard.press("Digit1");
    await page.step(40);
    p = at();
    await page.step(40);
    say("1 returns to the tour", far(p, at()) > 0.05);
}

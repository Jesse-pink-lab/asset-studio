// clay test dev/horse.ts : the cart horse, its harness, the carter and the halter from close by.
import type { Page } from "clay/test";
import { camera, play } from "../main";
import { setHour } from "../src/day";
import { lens } from "../src/render/pipeline";
import { cart, sendCart } from "../src/life/beasts";

export default async function horse(page: Page): Promise<void> {
    play.camera = false;
    lens.fade = 1;
    setHour(15.2);
    sendCart();
    await page.step(60);
    for (const [i, a, d, h, f] of [[0, 0.35, 5.2, 1.5, 40], [1, 1.35, 3.4, 1.7, 40], [2, -0.75, 5.4, 1.6, 40], [3, 0.8, 7.5, 2.4, 46]]) {
        await page.step(25);
        const c = cart.position, x = c.x + 2.9, z = c.z;
        camera.position.set(x + Math.sin(a) * d, c.y + h - 0.7, z + Math.cos(a) * d);
        camera.lookAt(x, c.y + 0.35, z);
        camera.fov = f;
        lens.enabled = false;
        await page.step(1);
        await page.screenshot({ path: `${i}.png` });
    }
}

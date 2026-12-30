// clay test dev/halter.ts : where the ring under the horse's jaw is, seen from the carter (x = his left, y = up, z = ahead), over a few steps.
import { Mesh, Object3D, Vector3 } from "three";
import { scene } from "clay";
import type { Page } from "clay/test";
import { play } from "../main";
import { setHour } from "../src/day";
import { lens } from "../src/render/pipeline";

export default async function halter(page: Page): Promise<void> {
    play.camera = false;
    lens.fade = 1;
    setHour(10);
    await page.step(240);
    const rings: Object3D[] = [], v = new Vector3(), w = new Vector3();
    scene.traverse((o: Object3D): void => { if (!(o instanceof Mesh) && Math.abs(o.position.x - 0.06) < 1e-4 && Math.abs(o.position.y + 0.31) < 1e-4 && Math.abs(o.position.z - 0.12) < 1e-4) rings.push(o); });
    const fists: Object3D[] = [];
    scene.traverse((o: Object3D): void => { if (Math.abs(o.position.x + 0.013) < 1e-4 && Math.abs(o.position.y + 0.075) < 1e-4 && Math.abs(o.position.z - 0.02) < 1e-4) fists.push(o); });
    let man: Object3D | null = fists[0];
    while (man !== null && man.name !== "figure" && man.parent !== null && man.parent !== scene) man = man.parent;
    for (let i = 0; i < 16; i++) {
        await page.step(9);
        rings[0].getWorldPosition(v);
        fists[0].getWorldPosition(w);
        const root = man!, k = root.getWorldScale(new Vector3()).x;
        root.worldToLocal(v);
        root.worldToLocal(w);
        console.log(`ring ${(v.x * k).toFixed(2)} ${(v.y * k).toFixed(2)} ${(v.z * k).toFixed(2)}   fist ${(w.x * k).toFixed(2)} ${(w.y * k).toFixed(2)} ${(w.z * k).toFixed(2)}   (${root.name}, scale ${k.toFixed(3)})`);
    }
}

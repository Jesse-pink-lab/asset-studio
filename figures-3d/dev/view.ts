// clay test dev/view.ts -- MODEL HOUR "az,el,dist,ty[,tx,tz,fov]" ... : one picture per view, on flat turf.
import { BufferGeometry, Float32BufferAttribute, Mesh, Object3D, PerspectiveCamera } from "three";
import { assets, process, renderer, scene, time } from "clay";
import type { Page } from "clay/test";
import { setHour } from "../src/day";
import { sky } from "../src/render/globals";
import { dress, looks } from "../src/render/materials";
import { drawFrame } from "../src/render/pipeline";

renderer.shadowMap.enabled = true;
const camera = new PerspectiveCamera(32, 16 / 9, 0.05, 2400);
scene.add(camera);
renderer.camera = camera;
const args = process.argv.slice(2);
setHour(Number(args[1] ?? "18.4"));

const g = new BufferGeometry();
const pos: number[] = [], nor: number[] = [], uv: number[] = [], col: number[] = [], idx: number[] = [];
const n = 40, size = 80;
for (let j = 0; j <= n; j++) for (let i = 0; i <= n; i++) {
    const x = (i / n - 0.5) * size, z = (j / n - 0.5) * size;
    pos.push(x, 0, z);
    nor.push(0, 1, 0);
    uv.push(x, z);
    col.push(0.33, 0.37, 0.17, 1);
}
for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
    const a = j * (n + 1) + i;
    idx.push(a, a + n + 1, a + 1, a + 1, a + n + 1, a + n + 2);
}
g.setAttribute("position", new Float32BufferAttribute(pos, 3));
g.setAttribute("normal", new Float32BufferAttribute(nor, 3));
g.setAttribute("uv", new Float32BufferAttribute(uv, 2));
g.setAttribute("color", new Float32BufferAttribute(col, 4));
g.setIndex(idx);
const ground = new Mesh(g, looks["leafy"]);
ground.receiveShadow = true;
scene.add(ground);

export function update(): void { sky.uTime.value = time.elapsed; }
export function lateUpdate(): void { drawFrame(camera, 1, undefined); }

export default async function view(page: Page): Promise<void> {
    const model = await assets.loadGltfAsync(`assets/models/${args[0]}.glb`);
    const root: Object3D = model.scene;
    dress(root, {});
    scene.add(root);
    for (let i = 2; i < args.length; i++) {
        const v = args[i].split(",").map((q: string): number => Number(q));
        const a = (v[0] * Math.PI) / 180, e = (v[1] * Math.PI) / 180, tx = v[4] ?? 0, tz = v[5] ?? 0;
        camera.fov = v[6] ?? 32;
        camera.position.set(tx + Math.sin(a) * Math.cos(e) * v[2], v[3] + Math.sin(e) * v[2], tz + Math.cos(a) * Math.cos(e) * v[2]);
        camera.lookAt(tx, v[3], tz);
        await page.step(4);
        await page.screenshot({ path: `${args[0]}-${i - 2}.png` });
    }
}

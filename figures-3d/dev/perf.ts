// clay test dev/perf.ts : GPU and render-thread time from a few of the scene's heaviest views.
import { renderer } from "clay";
import type { Page } from "clay/test";
import { camera, play } from "../main";
import { lens } from "../src/render/pipeline";

export default async function perf(page: Page): Promise<void> {
    play.camera = false;
    lens.fade = 1;
    renderer.trackTimestamp = true;
    const views = [[4, 5.4, 52, -1, 5.2, 0, 36], [22, 3.4, -4, 24, 3, -33, 60], [-40, 14, 40, 10, 3, -20, 50], [0, 30, 70, 0, 0, -20, 45]];
    for (const v of views) {
        camera.position.set(v[0], v[1], v[2]);
        camera.lookAt(v[3], v[4], v[5]);
        camera.fov = v[6];
        await page.step(40);
        let gpu = 0, cpu = 0;
        const n = 60;
        const t0 = performance.now();
        for (let i = 0; i < n; i++) {
            await page.step(1);
            gpu += renderer.info.render.timestamp;
            cpu += renderer.info.render.cpuTime;
        }
        const wall = (performance.now() - t0) / n;
        const r = renderer.info.render;
        console.log(`view ${v[0]},${v[1]},${v[2]}: gpu ${(gpu / n).toFixed(2)} ms, render cpu ${(cpu / n).toFixed(2)} ms, wall ${wall.toFixed(2)} ms, ${r.calls} draws, ${(r.triangles / 1e6).toFixed(1)}M tris`);
    }
    const m = renderer.info.gpu;
    console.log(`gpu memory: buffers ${(m.retainedBufferBytes / 1e6).toFixed(0)} MB, textures ${(m.retainedTextureBytes / 1e6).toFixed(0)} MB`);
}

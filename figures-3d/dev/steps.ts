// Does a movement advance evenly?  Writes, picture by picture, the step of time the engine gives, the movement's own clock and where the broom is: .agents/steps.json
//   clay run dev/steps.ts --headless --size 640x360 --fixed-fps 60 --wait-for-assets 1 --frames 260
import { writeFileSync } from "node:fs";
import { AnimationAction, AnimationMixer, Object3D, PerspectiveCamera, Vector3 } from "three";
import { assets, renderer, scene, time } from "clay";
const camera = new PerspectiveCamera(30, 16 / 9, 0.1, 100);
scene.add(camera);
renderer.camera = camera;
camera.position.set(0, 1, 4);
let act: AnimationAction | undefined, tool: Object3D | undefined;
const rows: number[][] = [], p = new Vector3();
async function begin(): Promise<void> {
    const m = await assets.loadGltfAsync("assets/models/folk/woman.glb"), o: Object3D = m.scene.clone();
    scene.add(o);
    const mix = new AnimationMixer(o), clip = m.animations.find((c) => c.name === "sweep");
    if (clip === undefined) throw new Error("no sweep");
    act = mix.clipAction(clip);
    act.play();
    tool = o.getObjectByName("propA");
}
void begin();
let given = 0;
export function update(dt: number): void { given = dt; }
export function lateUpdate(): void {
    if (act === undefined || tool === undefined) return;
    tool.getWorldPosition(p);
    rows.push([given, time.elapsed, act.time, p.x, p.y, p.z]);
    if (rows.length === 220) writeFileSync(".agents/steps.json", JSON.stringify(rows));
}

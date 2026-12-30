// clay run dev/pair.ts --headless ... with dev/pair.json beside it: two people who share one movement, on plain ground, as they stand to each other in the village.
import { AnimationMixer, Color, Mesh, MeshStandardMaterial, Object3D, PerspectiveCamera, PlaneGeometry, SkinnedMesh } from "three";
import { assets, renderer, scene, time } from "clay";
import { setHour } from "../src/day";
import { sky } from "../src/render/globals";
import { drawFrame, lens } from "../src/render/pipeline";
import spec from "./pair.json";

renderer.shadowMap.enabled = true;
const camera = new PerspectiveCamera(spec.fov, spec.aspect, 0.05, 900);
scene.add(camera);
renderer.camera = camera;
setHour(16.2);
lens.fade = 1;
const ground = new Mesh(new PlaneGeometry(80, 80), new MeshStandardMaterial({ color: new Color(0x6a6350), roughness: 1 }));
ground.rotation.x = -Math.PI / 2;
ground.receiveShadow = true;
scene.add(ground);
const mixers: AnimationMixer[] = [];
async function begin(): Promise<void> {
    for (const path of spec.models) {
        const m = await assets.loadGltfAsync(path), o: Object3D = m.scene.clone();
        scene.add(o);
        o.traverse((q: Object3D): void => {
            q.castShadow = true;
            q.receiveShadow = true;
            if (q instanceof SkinnedMesh) q.frustumCulled = false;
            if (q.name.startsWith("wear_")) q.visible = q.name === "wear_" + spec.clip;
            if (q.name === "wear") q.visible = o.getObjectByName("wear_" + spec.clip) === undefined;
        });
        const mix = new AnimationMixer(o), clip = m.animations.find((c) => c.name === spec.clip);
        if (clip === undefined) throw new Error("no movement " + spec.clip);
        mix.clipAction(clip).play();
        mixers.push(mix);
    }
}
void begin();
let frame = -1;
export function update(dt: number): void {
    sky.uTime.value = time.elapsed;
    if (mixers.length < spec.models.length) return;
    frame++;
    const v = spec.views[Math.min(spec.views.length - 1, Math.floor(frame / Math.round(spec.secs * 60)))], a = (v[0] * Math.PI) / 180;
    camera.position.set(Math.sin(a) * v[1], v[2] + v[3], Math.cos(a) * v[1]);
    camera.lookAt(0, v[2], 0);
}
export function lateUpdate(): void {
    drawFrame(camera, 1, undefined);
}

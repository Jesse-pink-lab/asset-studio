// clay test dev/folk.ts -- HOUR AZ DIST TY FOV name[@clip[@seconds]] ... : a line-up of characters or animals, posed by a clip if one is named.
import { AnimationClip, AnimationMixer, Color, Mesh, MeshStandardMaterial, Object3D, PerspectiveCamera, PlaneGeometry } from "three";
import { assets, process, renderer, scene, time } from "clay";
import type { Page } from "clay/test";
import { setHour } from "../src/day";
import { sky } from "../src/render/globals";
import { drawFrame } from "../src/render/pipeline";

renderer.shadowMap.enabled = true;
const args = process.argv.slice(2);
const camera = new PerspectiveCamera(Number(args[4]), 16 / 9, 0.05, 2400);
scene.add(camera);
renderer.camera = camera;
setHour(Number(args[0]));
const ground = new Mesh(new PlaneGeometry(60, 60), new MeshStandardMaterial({ color: new Color(0x5d5a38), roughness: 1 }));
ground.rotation.x = -Math.PI / 2;
ground.receiveShadow = true;
scene.add(ground);
const moves = assets.gltf("assets/models/folk/moves.glb").animations;
export function update(): void { sky.uTime.value = time.elapsed; }
export function lateUpdate(): void { drawFrame(camera, 1, undefined); }

export default async function view(page: Page): Promise<void> {
    const names = args.slice(5);
    for (let i = 0; i < names.length; i++) {
        const [name, clip, at] = names[i].split("@");
        const m = await assets.loadGltfAsync(`assets/models/${name}.glb`);
        const o: Object3D = m.scene.clone();
        o.position.x = (i - (names.length - 1) / 2) * 1.15;
        o.traverse((q: Object3D): void => {
            q.castShadow = true;
            q.receiveShadow = true;
            if (q instanceof Mesh) q.frustumCulled = false;
        });
        scene.add(o);
        if (clip !== undefined) {
            const src = [...m.animations, ...moves].find((c: AnimationClip): boolean => c.name === clip);
            if (src === undefined) throw new Error("no clip " + clip);
            const mix = new AnimationMixer(o);
            const act = mix.clipAction(src);
            act.play();
            act.time = Number(at ?? "0");
            act.timeScale = 0;
        }
    }
    const a = (Number(args[1]) * Math.PI) / 180, d = Number(args[2]), ty = Number(args[3]);
    camera.position.set(Math.sin(a) * d, ty + 0.12 * d, Math.cos(a) * d);
    camera.lookAt(0, ty, 0);
    await page.step(4);
    await page.screenshot({ path: "folk.png" });
}

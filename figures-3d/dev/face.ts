// One face, close: the storyteller at his table while he tells, as he was (before) or with the living face (after).
//   clay run dev/face.ts --headless --size 900x900 --fixed-fps 60 --wait-for-assets 1 --frames N --capture-video X.mp4        what to show stands in dev/face.json
import { writeFileSync } from "node:fs";
import { AnimationAction, AnimationMixer, Color, Mesh, MeshStandardMaterial, Object3D, PerspectiveCamera, PlaneGeometry, SkinnedMesh, Vector3 } from "three";
import { assets, renderer, scene, time } from "clay";
import { setHour } from "../src/day";
import { sky } from "../src/render/globals";
import { drawFrame, lens } from "../src/render/pipeline";
import { tool } from "../src/life/gear";
import { brows } from "../src/life/brows";
import { FARMER, Mien, TELLER } from "../src/life/mien";
import { shine } from "../src/life/shine";
import { RATE, speech, TALE } from "../src/life/speech";
import spec from "./face.json";

renderer.shadowMap.enabled = true;
const camera = new PerspectiveCamera(spec.fov, 1, 0.05, 900);
scene.add(camera);
renderer.camera = camera;
setHour(spec.hour);
lens.fade = 1;
const ground = new Mesh(new PlaneGeometry(80, 80), new MeshStandardMaterial({ color: new Color(0x5d5a48), roughness: 1 })), wall = new Mesh(new PlaneGeometry(12, 6), new MeshStandardMaterial({ color: new Color(0x6d6552), roughness: 1 }));
ground.rotation.x = -Math.PI / 2;
wall.position.set(0, 2, -2.6);
for (const m of [ground, wall]) { m.receiveShadow = true; scene.add(m); }
const rows: number[][] = [];
let mien: Mien | undefined, playing: AnimationAction | undefined, old: Mesh | undefined, root: Object3D | undefined, spent = 0, ticks = 0;
async function begin(): Promise<void> {
    const m = await assets.loadGltfAsync(spec.model), o: Object3D = m.scene.clone();
    scene.add(o);
    o.traverse((q: Object3D): void => {
        q.castShadow = q.receiveShadow = true;
        if (q instanceof SkinnedMesh) q.frustumCulled = false;
        if (q instanceof Mesh && q.name === "skin" && q.morphTargetDictionary.has("talk")) old = q;
        for (const k of ["wear_", "skirt_"]) if (q.name.startsWith(k)) q.visible = q.name === k + spec.clip;
    });
    shine(o);
    const cup = o.getObjectByName("propA");
    if (cup !== undefined && spec.clip === "tell") { const c = tool("mug"); c.scale.setScalar(1 / (o.getObjectByName("figure")?.scale.x ?? 1)); cup.add(c); }
    const mix = new AnimationMixer(o), clip = m.animations.find((c) => c.name === spec.clip);
    if (clip === undefined) throw new Error("no movement " + spec.clip);
    playing = mix.clipAction(clip);
    playing.play();
    playing.time = spec.from;
    if (o.getObjectByName("eyeL") !== undefined) {
        // For choosing how a face rests: a mixture in the file takes the place of the one in the table.
        mien = new Mien(o, spec.temper === "farmer" ? FARMER : TELLER, 7);
        if (spec.rest !== "") mien.settle(spec.rest);
    }
    root = o;
}
void begin();
const spot = new Vector3(spec.at[0], spec.at[1], spec.at[2]), faces = [new Vector3(0.25, 1.17, 1.55), new Vector3(-1.5, 1.25, 1.9)], eye = new Vector3();
let jaw = 0, brow = 0, shown = 0, found = 0;
export function update(): void {
    sky.uTime.value = time.elapsed;
    // Whoever does not sit still is looked for: a place above the joint of the head, in the turn of the body.
    if (spec.follow && root !== undefined) {
        const h = root.getObjectByName("head");
        if (h !== undefined) { h.getWorldPosition(eye); eye.y += spec.above; if (++found < 4) spot.copy(eye); else spot.lerp(eye, 0.04); }
    }
    const a = (spec.angle * Math.PI) / 180;
    camera.position.set(spot.x + Math.sin(a) * spec.dist, spot.y + spec.rise, spot.z + Math.cos(a) * spec.dist);
    camera.lookAt(spot.x, spot.y, spot.z);
}
export function lateUpdate(): void {
    if (playing !== undefined && root !== undefined) {
        shown += 1 / 60;
        if (mien !== undefined) {
            camera.getWorldPosition(eye);
            const t0 = performance.now();
            mien.tick(1 / 60, spec.clip, playing.time, 0, { faces, player: spec.player ? eye : undefined });
            spent += performance.now() - t0;
            ticks++;
            const g = mien.gaze;
            if (spec.log) rows.push([ticks, g.left.yaw, g.left.pitch, g.shut, g.jumping ? 1 : 0, ["face", "crowd", "hand", "air", "player"].indexOf(mien.looking), g.headYaw, g.headPitch].map((v) => Math.round(v * 100) / 100));
            if (ticks % 600 === 0) console.log("face: " + (spent / ticks).toFixed(4) + " ms a picture");
            if (spec.log && ticks === 3600) writeFileSync(".agents/face/gaze.json", JSON.stringify(rows));
        } else if (old !== undefined) {
            const at = (TALE + playing.time) * RATE, i = Math.floor(at) % speech.length, want = speech[i] + (speech[(i + 1) % speech.length] - speech[i]) * (at - Math.floor(at)), w = shown % 3.7, d = old.morphTargetDictionary, f = old.morphTargetInfluences;
            jaw += (want - jaw) * 0.35;
            brow = brows(brow, jaw, 1 / 60);
            f[d.get("talk")!] = Math.min(1.9, jaw * 1.75);
            f[d.get("smile")!] = 0.15;
            f[d.get("brow")!] = Math.min(1, 0.3 + brow * 0.7);
            f[d.get("blink")!] = w < 0.16 ? Math.sin((w / 0.16) * Math.PI) : 0;
        }
    }
    drawFrame(camera, 1, undefined);
}

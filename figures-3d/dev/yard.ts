// Films one made thing or animal in the game's own light: round it once, then close, with a man beside it for size. Settings in dev/yard.json.
import { AnimationMixer, Color, Group, Mesh, MeshStandardMaterial, Object3D, PerspectiveCamera, PlaneGeometry, SkinnedMesh, Vector3 } from "three";
import { assets, renderer, scene, time } from "clay";
import { setHour } from "../src/day";
import { sky } from "../src/render/globals";
import { drawFrame, lens } from "../src/render/pipeline";
import { dress } from "../src/render/materials";
import spec from "./yard.json";

renderer.shadowMap.enabled = true;
const camera = new PerspectiveCamera(30, 16 / 9, 0.02, 900);
scene.add(camera);
renderer.camera = camera;
lens.fade = 1;
const ground = new Mesh(new PlaneGeometry(80, 80), new MeshStandardMaterial({ color: new Color(0x6a6350), roughness: 1 }));
ground.rotation.x = -Math.PI / 2;
ground.receiveShadow = true;
scene.add(ground);
// Planks that run past under an animal that walks on the spot, so that a sliding foot shows.
const planks: Mesh[] = [];
for (let i = 0; i < 24; i++) {
    const m = new Mesh(new PlaneGeometry(2.6, 0.12), new MeshStandardMaterial({ color: i % 4 === 0 ? 0x8a6a48 : 0x4a3a2a, roughness: 0.95 }));
    m.rotation.x = -Math.PI / 2;
    m.receiveShadow = true;
    m.visible = false;
    scene.add(m);
    planks.push(m);
}
const table = new Group(), size = new Vector3();
scene.add(table);
/** Clothes come once per movement; only the right ones show. */
function coat(o: Object3D, clip: string): void {
    o.traverse((q: Object3D): void => {
        if (q.name.startsWith("wear_")) q.visible = q.name === "wear_" + clip;
        if (q.name === "wear") q.visible = o.getObjectByName("wear_" + clip) === undefined;
    });
}
let ready = false, shown = 0, man: Object3D | undefined;
type Take = { clip: string; secs: number; from: number; to: number; up: number; far: number; hour: number; look: number; pace: number; alone: boolean };
const takes: Take[] = spec.takes;
const actions = new Map<string, () => void>();
async function begin(): Promise<void> {
    const m = await assets.loadGltfAsync(spec.model), o: Object3D = m.scene.clone();
    dress(o, {});
    o.traverse((q: Object3D): void => {
        q.castShadow = true;
        q.receiveShadow = true;
        if (q instanceof SkinnedMesh) q.frustumCulled = false;
    });
    table.add(o);
    // Tools have their origin where the hand grips them; here they stand on the ground.
    o.position.y = spec.lift;
    size.set(spec.size[0], spec.size[1], spec.size[2]);
    if (m.animations.length > 0) {
        const mx = new AnimationMixer(o);
        for (const c of m.animations) actions.set(c.name, () => {
            mx.stopAllAction();
            mx.clipAction(c).reset().play();
            coat(o, c.name);
        });
    }
    if (spec.man) {
        const who = await assets.loadGltfAsync("assets/models/folk/farmer3.glb"), f = who.scene.clone(), pose = who.animations.find((c) => c.name === "rest");
        dress(f, {});
        f.traverse((q: Object3D): void => { q.castShadow = true; q.receiveShadow = true; if (q instanceof SkinnedMesh) q.frustumCulled = false; });
        coat(f, "rest");
        f.position.set(-0.55 - Math.max(size.x, size.z) * 0.5, 0, -0.25);
        scene.add(f);
        man = f;
        if (pose !== undefined) { const mm = new AnimationMixer(f); mm.clipAction(pose).play(); }
    }
    ready = true;
}
void begin();
let now = -1;
export function update(dt: number): void {
    sky.uTime.value = time.elapsed;
    if (ready) shown += dt;
    let i = 0, t = shown;
    while (i < takes.length - 1 && t >= takes[i].secs) { t -= takes[i].secs; i++; }
    const k = takes[i], u = Math.min(1, t / k.secs), a = ((k.from + (k.to - k.from) * u) * Math.PI) / 180, e = (k.up * Math.PI) / 180;
    if (ready && i !== now) {
        now = i;
        setHour(k.hour);
        actions.get(k.clip)?.();
        for (const p of planks) p.visible = k.pace > 0;
        // He steps out of the picture while the camera goes round.
        if (man !== undefined) man.visible = !k.alone;
    }
    for (let j = 0; j < planks.length; j++) planks[j].position.set(0, 0.004, ((((j * 0.3 - shown * k.pace + 3.6) % 7.2) + 7.2) % 7.2) - 3.6);
    const reach = Math.max(size.y, Math.hypot(size.x, size.z) * 0.62), d = (reach / Math.tan((camera.fov * Math.PI) / 360)) * 0.62 * k.far;
    camera.position.set(Math.sin(a) * Math.cos(e) * d, Math.max(0.05, size.y * k.look + Math.sin(e) * d), Math.cos(a) * Math.cos(e) * d);
    camera.lookAt(0, size.y * k.look, 0);
}
export function lateUpdate(): void { drawFrame(camera, 1, undefined); }

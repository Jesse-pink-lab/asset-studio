// clay run dev/stage.ts --headless ... with STAGE.json beside it: films one villager doing one job, close, on plain ground.
import { Mesh, MeshStandardMaterial, Object3D, PerspectiveCamera, PlaneGeometry, AnimationAction, AnimationMixer, SkinnedMesh, CylinderGeometry, BoxGeometry, Color, Matrix4, Vector3 } from "three";
import { assets, renderer, scene, time } from "clay";
import { setHour } from "../src/day";
import { sky } from "../src/render/globals";
import { drawFrame, lens } from "../src/render/pipeline";
import { dress } from "../src/render/materials";
import { tool } from "../src/life/gear";
import { brows } from "../src/life/brows";
import { Hanging } from "../src/life/hanging";
import { laughing } from "../src/life/laughs";
import { RATE, speech, TALE } from "../src/life/speech";
import spec from "./stage_0.json";

renderer.shadowMap.enabled = true;
const camera = new PerspectiveCamera(spec.fov, spec.aspect, 0.05, 900);
scene.add(camera);
renderer.camera = camera;
setHour(spec.hour);
lens.fade = 1;
const ground = new Mesh(new PlaneGeometry(80, 80), new MeshStandardMaterial({ color: new Color(0x6a6350), roughness: 1 }));
ground.rotation.x = -Math.PI / 2;
ground.receiveShadow = true;
scene.add(ground);
const wood = new MeshStandardMaterial({ color: 0x5a3f28, roughness: 0.9 }), iron = new MeshStandardMaterial({ color: 0x4a4c50, roughness: 0.5, metalness: 0.4 });
type Block = { p: number[]; s: number[]; round: boolean; iron: boolean; turn: number };
const blocks: Block[] = spec.boxes;
for (const b of blocks) {
    const m = new Mesh(b.round ? new CylinderGeometry(b.s[0] / 2, b.s[2] / 2, b.s[1], 28) : new BoxGeometry(b.s[0], b.s[1], b.s[2]), b.iron ? iron : wood);
    m.position.set(b.p[0], b.p[1] + spec.lift, b.p[2]);
    m.rotation.y = b.turn;
    m.castShadow = true;
    m.receiveShadow = true;
    scene.add(m);
}
type Thing = { name: string; p: number[]; turn: number; size: number };
const things: Thing[] = spec.things;
for (const q of things) {
    if (q.name === "") continue;
    const c = tool(q.name);
    c.position.set(q.p[0], q.p[1] + spec.lift, q.p[2]);
    c.rotation.y = q.turn;
    c.scale.setScalar(q.size);
    scene.add(c);
}
// A fishing line from a point on the first tool to a place in the world.
const line = new Mesh(new CylinderGeometry(0.0016, 0.0016, 1, 5), new MeshStandardMaterial({ color: 0xe8e4d8, roughness: 0.6 })), from = new Object3D(), a3 = new Vector3(), b3 = new Vector3(), up = new Vector3(0, 1, 0);
const hasLine = spec.line.length === 6;
line.visible = hasLine;
if (hasLine) from.position.set(spec.line[0], spec.line[1], spec.line[2]);
scene.add(line);
// Planks that run past under somebody who walks on the spot, so that a sliding foot shows.
const planks: Mesh[] = [];
if (spec.speed > 0) for (let i = 0; i < 16; i++) {
    const m = new Mesh(new BoxGeometry(1.7, 0.02, 0.17), new MeshStandardMaterial({ color: i % 4 === 0 ? 0x8a6a48 : 0x4a3a2a, roughness: 0.95 }));
    m.receiveShadow = true;
    scene.add(m);
    planks.push(m);
}
// A pull on a chain that the right hand works: x, y, z of where it hangs, let go after so many seconds, taken again at, and where it swings meanwhile.
const hemp = new MeshStandardMaterial({ color: 0x8a744c, roughness: 0.95 }), chain = new Mesh(new CylinderGeometry(0.008, 0.008, 1, 6), hemp), toggle = tool("pull"), pull: number[] = spec.pull, fist = new Vector3(), palm = new Vector3(), hang = new Vector3(), side = new Vector3(), ahead = new Vector3(), basis = new Matrix4();
chain.visible = toggle.visible = pull.length > 1;
scene.add(chain, toggle);
// The log that the axe has just split: two halves tip apart and fall off the block.
const splits: number[] = spec.splits, halves: Object3D[] = [];
if (splits[0] >= 0) for (let i = 0; i < 2; i++) {
    const g = assets.gltf("assets/models/loose.glb").scene.getObjectByName("halflog")!.clone();
    dress(g, {});
    g.visible = false;
    scene.add(g);
    halves.push(g);
}
let second: Object3D | undefined, whole = spec.secs;
function fall(t: number): void {
    let since = 99;
    for (const h of splits) { const d = t - h + 0.03; since = Math.min(since, d >= 0 ? d : d + whole); }
    // What was one log a moment ago is not drawn while the next one takes its place among those that wait.
    if (second !== undefined) second.visible = since > 0.06;
    for (let i = 0; i < halves.length; i++) {
        const e = i === 0 ? -1 : 1, g = halves[i], vx = e * (1.25 + 0.2 * i), vy = 1.45 + 0.2 * i, down = 0.055 + spec.lift, y0 = 0.663 + spec.lift, land = (vy + Math.sqrt(vy * vy + 2 * 9.81 * (y0 - down))) / 9.81, s = Math.min(since, land), roll = Math.max(0, Math.min(1, (since - land) / 0.35));
        g.visible = since < 4;
        g.position.set(e * 0.009 + vx * s + e * 0.10 * roll * (2 - roll), Math.max(down, y0 + vy * s - 4.905 * s * s), 0.95 + 0.12 * e * s);
        // Bark outside, the fresh faces towards each other; each half tips outwards and comes to lie on its back.
        g.rotation.set(0, (-e * Math.PI) / 2, 0);
        g.rotateX(-Math.min(1, s / land) * Math.PI * 0.5);
    }
}
function between(m: Mesh, a: Vector3, b: Vector3): void {
    m.position.addVectors(a, b).multiplyScalar(0.5);
    ahead.subVectors(b, a);
    m.scale.y = Math.max(0.01, ahead.length());
    m.quaternion.setFromUnitVectors(up, ahead.normalize());
}
// A halter rope from the right fist to the ring under a horse's jaw, which is not shown; its loose end hangs from the fist.
const rope = new Hanging(9, 0.6, 0.009), loose = new Hanging(6, 0.42, 0.0085), ring: number[] = spec.rope;
let hand: Object3D | undefined, playing: AnimationAction | undefined, face: Mesh | undefined, jaw = 0, brow = 0;
const speaks = ["tell", "talk", "sell", "call", "chat", "gossip"].includes(spec.clip.split("_")[0]);
let ready = false;
async function begin(): Promise<void> {
    const m = await assets.loadGltfAsync(spec.model), o: Object3D = m.scene.clone();
    scene.add(o);
    o.position.y = spec.lift;
    o.traverse((q: Object3D): void => {
        q.castShadow = true;
        q.receiveShadow = true;
        if (q instanceof SkinnedMesh) q.frustumCulled = false;
        if (q instanceof Mesh && q.morphTargetDictionary.has("talk")) face = q;
        for (const k of ["wear_", "skirt_"]) if (q.name.startsWith(k)) q.visible = q.name === k + spec.clip;
        if (q.name === "wear") q.visible = o.getObjectByName("wear_" + spec.clip) === undefined;
    });
    for (const [bone, name] of [["propA", spec.propA], ["propB", spec.propB]]) {
        if (name === "") continue;
        const b = o.getObjectByName(bone);
        if (b === undefined) throw new Error("no " + bone);
        const c = tool(name);
        // Figures are scaled to their height; tools keep their real size.
        c.scale.setScalar(1 / (o.getObjectByName("figure")?.scale.x ?? 1));
        b.add(c);
        if (bone === "propA") c.add(from);
        else second = c;
    }
    const mix = new AnimationMixer(o), clip = m.animations.find((c) => c.name === spec.clip);
    if (clip === undefined) throw new Error("no movement " + spec.clip);
    playing = mix.clipAction(clip);
    whole = clip.duration;
    playing.play();
    hand = o.getObjectByName("handR");
    ready = true;
}
void begin();
let shown = 0, frame = -1;
// Only certain moments: each stands still for so many pictures, view after view.
const moments: number[] = spec.times, still = moments[0] >= 0;
export function update(dt: number): void {
    sky.uTime.value = time.elapsed;
    if (ready) { shown += dt; frame++; }
    if (still && playing !== undefined) {
        playing.timeScale = 0;
        playing.time = shown = moments[Math.floor(Math.max(0, frame) / spec.hold) % moments.length];
    }
    for (let i = 0; i < planks.length; i++) planks[i].position.set(0, -0.0095, ((((i * 0.4 - shown * spec.speed + 1.6) % 6.4) + 6.4) % 6.4) - 3.2);
    // Two views, one after the other.
    const v = spec.views[Math.min(spec.views.length - 1, Math.floor(still ? Math.max(0, frame) / spec.hold / moments.length : Math.max(0, frame) / Math.round(spec.secs * 60)))], a = (v[0] * Math.PI) / 180;
    camera.position.set(v[2] + Math.sin(a) * v[1], v[3] + v[5] + spec.lift, v[4] + Math.cos(a) * v[1]);
    camera.lookAt(v[2], v[3] + spec.lift, v[4]);
}
export function lateUpdate(): void {
    // Mouth and eyelids, as in the village.
    if (face !== undefined && playing !== undefined) {
        const at = (TALE + playing.time) * RATE, i = Math.floor(at) % speech.length, want = speaks ? speech[i] + (speech[(i + 1) % speech.length] - speech[i]) * (at - Math.floor(at)) : 0, w = shown % 3.7;
        jaw += (want - jaw) * 0.35;
        const glad = laughing(spec.clip, playing.time);
        face.morphTargetInfluences[face.morphTargetDictionary.get("talk")!] = Math.min(1.9, jaw * 1.75 + glad * 0.55);
        const smile = face.morphTargetDictionary.get("smile");
        if (smile !== undefined) face.morphTargetInfluences[smile] = spec.model.includes("goodwife") ? -0.2 : 0.15 + glad * 0.9;
        const up = face.morphTargetDictionary.get("brow");
        brow = brows(brow, speaks ? jaw : 0.4 + 0.18 * Math.max(0, Math.sin(shown * 0.7)), 1 / 60);
        if (up !== undefined) face.morphTargetInfluences[up] = Math.min(1, (speaks ? 0.3 : 0.12) + brow * 0.7 + glad * 0.4);
        face.morphTargetInfluences[face.morphTargetDictionary.get("blink")!] = w < 0.16 ? Math.sin((w / 0.16) * Math.PI) : 0;
    }
    if (halves.length > 0 && playing !== undefined) fall(playing.time);
    if (pull.length > 1 && hand !== undefined && playing !== undefined) {
        const t = playing.time, k = Math.max(1 - Math.max(0, Math.min(1, (t - pull[3]) / 0.35)), Math.max(0, Math.min(1, (t - pull[4] + 0.25) / 0.25)));
        // Where the toggle lies in his fist, and which way it points: measured by art/motion/grips.py, as in the village (src/life/things.ts).
        palm.set(-0.0161, -0.0781, 0.0261);
        hand.localToWorld(palm);
        fist.set(pull[5], pull[6], pull[7]).lerp(palm, k);
        side.set(-0.5, -0.304, 0.811).transformDirection(hand.matrixWorld);
        hang.set(pull[0], pull[1], pull[2]).sub(fist).normalize();
        side.addScaledVector(hang, -side.dot(hang)).normalize();
        ahead.crossVectors(side, hang);
        basis.makeBasis(side, hang, ahead);
        toggle.position.copy(fist);
        toggle.quaternion.setFromRotationMatrix(basis);
        fist.addScaledVector(hang, 0.74);
        hang.set(pull[0], pull[1], pull[2]);
        between(chain, fist, hang);
    }
    if (ring.length === 3 && hand !== undefined && playing !== undefined) {
        const w = (playing.time / whole) * Math.PI * 2;
        palm.set(-0.013, -0.075, 0.02);
        hand.localToWorld(palm);
        fist.set(ring[0] - 0.05 * Math.sin(w), ring[1] + 0.03 * Math.sin(2 * w), ring[2] + 0.02 * Math.cos(2 * w));
        rope.swing(palm, fist, 1 / 60);
        loose.swing(palm, undefined, 1 / 60);
    }
    if (hasLine && ready) {
        from.getWorldPosition(a3);
        b3.set(spec.line[3], spec.line[4] + spec.lift, spec.line[5]);
        line.position.copy(a3).add(b3).multiplyScalar(0.5);
        b3.sub(a3);
        line.scale.y = b3.length();
        line.quaternion.setFromUnitVectors(up, b3.normalize());
    }
    drawFrame(camera, 1, undefined);
}

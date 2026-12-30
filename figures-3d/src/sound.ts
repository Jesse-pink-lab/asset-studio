// What the village sounds like: loops that sit where they are made, and single sounds tied to the things that make them.
import { Audio, AudioListener, Object3D, PerspectiveCamera, PositionalAudio, Vector3 } from "three";
import { assets, audio, AudioBuffer, scene } from "clay";
import { clock } from "./day";
import { river, SQUARE, WHEEL } from "./world/layout";
import { mark } from "./world/town";
import { chopper, lutist, moveOf } from "./life/folk";
import { cart, flockAt, hoof } from "./life/beasts";
import { blow, toll } from "./life/things";
import { footfall } from "./camera";
import { knocks } from "./life/loose";
import { hash1 } from "./world/noise";

const clips = {
    river: assets.audio("assets/audio/river.wav"), mill: assets.audio("assets/audio/mill.wav"), leaves: assets.audio("assets/audio/leaves.wav"), fire: assets.audio("assets/audio/fire.wav"), birds: assets.audio("assets/audio/birds.wav"),
    night: assets.audio("assets/audio/night.wav"), murmur: assets.audio("assets/audio/murmur.wav"), cart: assets.audio("assets/audio/cart.wav"), anvil: assets.audio("assets/audio/anvil.wav"), chop: assets.audio("assets/audio/chop.wav"),
    bell: assets.audio("assets/audio/bell.wav"), clop: assets.audio("assets/audio/clop.wav"), sheep: assets.audio("assets/audio/sheep.wav"), cow: assets.audio("assets/audio/cow.wav"), hen: assets.audio("assets/audio/hen.wav"), goose: assets.audio("assets/audio/goose.wav"), gittern: assets.audio("assets/audio/gittern.wav"), knock: assets.audio("assets/audio/knock.wav"), step: assets.audio("assets/audio/step.wav"), crock: assets.audio("assets/audio/crock.wav"),
    clang: assets.audio("assets/audio/clang.wav"), thump: assets.audio("assets/audio/thump.wav"), clunk: assets.audio("assets/audio/clunk.wav"),
};
/** What a thing says when it is dropped, by what it is made of. */
const voices: Record<string, AudioBuffer> = { wood: clips.knock, metal: clips.clang, soft: clips.thump, stone: clips.clunk, crock: clips.clunk };
const listener = new AudioListener();
/** Overall level; the balance between sounds is set where each one is used. */
const LOUD = 2.6;
export function ears(camera: PerspectiveCamera): void { camera.add(listener); }
function placed(clip: AudioBuffer, at: Vector3 | Object3D, near: number, volume: number): PositionalAudio {
    const s = new PositionalAudio(listener);
    s.setRefDistance(near);
    s.setBuffer(clip);
    s.setLoop(true);
    s.setVolume(volume * LOUD);
    if (at instanceof Object3D) at.add(s);
    else {
        s.position.copy(at);
        scene.add(s);
    }
    s.play();
    return s;
}
function around(clip: AudioBuffer): Audio {
    const s = new Audio(listener);
    s.setBuffer(clip);
    s.setLoop(true);
    s.setVolume(0);
    s.play();
    return s;
}
const stream = placed(clips.river, new Vector3(0, 0.2, 0), 7, 0.5);
placed(clips.mill, new Vector3(WHEEL.x, WHEEL.y - 1, WHEEL.z + 1), 5, 0.85);
placed(clips.fire, mark("smithy.fire").at, 2.2, 0.6);
const crowd = placed(clips.murmur, new Vector3(SQUARE.x, 3, SQUARE.z), 6, 0.5);
const wheels = placed(clips.cart, cart, 3, 0.5);
/** The tune is started afresh each time the boy begins his round, so that the strokes one hears are the strokes one sees. */
let strum = 1e9, walked = 0;
const birds = around(clips.birds), leaves = around(clips.leaves), night = around(clips.night);

const p = new Vector3();
let chopped = false, blown = -9, rung = 0, tolled = -99, step = 0, call = 4, seed = 1;
const roll = (): number => hash1(seed += 1.73);
export function hear(eye: Vector3, dt: number, time: number): void {
    // The river is heard from its nearest point.
    let best = 1e9;
    for (const q of river) {
        const d = (q.x - eye.x) ** 2 + (q.z - eye.z) ** 2;
        if (d < best) {
            best = d;
            stream.position.set(q.x, 0.2, q.z);
        }
    }
    const h = clock.hour, day = Math.min(1, Math.max(0, (h - 5.2) / 1.0)) * Math.min(1, Math.max(0, (20.6 - h) / 1.2)), high = Math.min(1, Math.max(0, (eye.y - 3) / 30));
    birds.setVolume((0.2 * day * (h < 9 ? 1.25 : 0.85)) * LOUD);
    night.setVolume((0.13 * (1 - day)) * LOUD);
    leaves.setVolume((0.11 + 0.12 * high) * LOUD);
    crowd.setVolume((h > 6.4 && h < 20 ? 0.5 : 0.05) * LOUD);
    if (lutist.current === "lute" && !lutist.hidden) {
        const beat = lutist.clock();
        if (beat < strum) audio.playOneShot(clips.gittern, 0.5 * LOUD, lutist.root.getWorldPosition(p), 1);
        strum = beat;
    } else strum = 1e9;
    const stride = footfall();
    if (stride !== walked) {
        walked = stride;
        audio.playOneShot(clips.step, 0.22 * LOUD, p.set(eye.x, eye.y - 1.6, eye.z), 0.88 + 0.24 * roll());
    }
    // Whatever falls over, falls loudly; not more than a few at once.
    for (let i = 0; i < Math.min(3, knocks.length); i++) {
        const k = knocks[i];
        if (k.hard > 0.5) audio.playOneShot(k.clay ? clips.crock : voices[k.stuff] ?? clips.knock, Math.min(1, k.hard * 0.16) * LOUD, p.set(k.x, k.y, k.z), k.clay ? 0.9 + 0.25 * roll() : 0.75 + 0.5 * roll());
    }
    wheels.setVolume((hoof.moving ? 0.5 : 0) * LOUD);

    if (blow.at !== blown) {
        blown = blow.at;
        audio.playOneShot(clips.anvil, 0.55 * LOUD * blow.hard, mark("smithy.anvil").at, 0.96 + 0.08 * roll());
    }
    const falls = moveOf("carter", "chop").hits, at = chopper.clock(), down = falls.some((f) => at >= f && at < f + 0.4);
    if (down && !chopped && !chopper.hidden) {
        chopped = true;
        audio.playOneShot(clips.chop, 0.6 * LOUD, chopper.root.getWorldPosition(p), 0.92 + 0.16 * roll());
    }
    if (!down) chopped = false;
    if (toll.at !== tolled) {
        tolled = toll.at;
        rung = 0;
    }
    if (rung < toll.count && time - toll.at > 0.9 + rung * 2.6) {
        rung++;
        audio.playOneShot(clips.bell, 0.9 * LOUD, mark("chapel.bell").at, 1);
    }
    if (hoof.moving) {
        step += dt;
        if (step > 0.31) {
            step -= 0.31;
            audio.playOneShot(clips.clop, 0.35 * LOUD, cart.position, 0.85 + 0.3 * roll());
        }
    }
    call -= dt;
    if (call < 0 && day > 0.2) {
        call = 2.2 + 5 * roll();
        const k = roll();
        if (k < 0.45) audio.playOneShot(clips.sheep, 0.4 * LOUD, p.copy(flockAt(roll())), 0.8 + 0.5 * roll());
        else if (k < 0.55) audio.playOneShot(clips.cow, 0.6 * LOUD, p.set(49.6, 4, 31.4), 0.88 + 0.2 * roll());
        else if (k < 0.85) audio.playOneShot(clips.hen, 0.32 * LOUD, roll() < 0.5 ? p.set(27.6, 2.4, -13.2) : p.set(-25.8, 2.4, 6.6), 0.9 + 0.25 * roll());
        else audio.playOneShot(clips.goose, 0.35 * LOUD, p.set(10.6, 1.4, 14.2), 0.9 + 0.2 * roll());
    }
}

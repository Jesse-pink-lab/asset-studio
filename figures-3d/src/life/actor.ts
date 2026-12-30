// A living thing in the scene: a cloned model, its clips with cross-fades, a face, hands that hold, and walking along a path.
import { brows } from "./brows";
import { laughing } from "./laughs";
import { AnimationAction, AnimationClip, AnimationMixer, Mesh, Object3D, SkinnedMesh, Sphere, Vector3 } from "three";
import { scene } from "clay";
import { LAYER_MIRROR } from "../render/materials";
import { riverDistance, walkHeight } from "../world/height";
import { Around, Mien, Temper } from "./mien";
import { shine } from "./shine";
import { RATE, speech, TALE } from "./speech";

type Face = { mesh: Mesh; blink: number; smile: number; talk: number; brow: number; /** The other side of the mouth and of the brows, where the model has them apart (art/codes.py). */ smile2: number; brow2: number; wide: number };
/** Movements during which somebody speaks. */
const spoken = new Set(["talk", "sell", "call", "tell", "chat"]);

export type Stop = { x: number; z: number; wait?: number; clip?: string; face?: number; act?: string };

export class Actor {
    readonly root: Object3D;
    readonly mixer: AnimationMixer;
    private readonly clips = new Map<string, AnimationClip>();
    private readonly actions = new Map<string, AnimationAction>();
    private readonly meshes: Mesh[] = [];
    /** Clothes come once for every movement, with the folds simulated for it; "" fits any. */
    private readonly coats = new Map<string, Mesh>();
    private worn = "?";
    private change = 0;
    private wear(clip: string): void {
        if (this.coats.size === 0) return;
        const name = this.coats.has(clip) ? clip : this.coats.has("") ? "" : [...this.coats.keys()][0];
        if (name === this.worn) return;
        this.worn = name;
        for (const [k, m] of this.coats) m.visible = k === name;
    }
    current = "";
    x = 0;
    z = 0;
    heading = 0;
    lift = 0;
    /** Metres per second at the walk clip's own pace. */
    pace: number;
    speed: number;
    /** 0 standing .. 1 at full walking speed: nobody stops or sets off at once. */
    drive = 0;
    /** Which of the cast this is. */
    kind = "";
    hidden = false;
    private face: Face | undefined;
    /** Eyes that look at something and a face that lives (mien.ts), for those whose model has them and who were given a temper. */
    mien: Mien | undefined;
    private temper: Temper | undefined;
    private seed = 1;
    private close: Mesh[] = [];
    /** What this person is like. */
    nature(t: Temper, seed: number): void { this.temper = t; this.seed = seed; }
    private lid = 0;
    private wink = Math.random() * 4;
    mood = Math.random() * 0.35;
    private jaw = 0;
    private brow = 0;
    private check = 0;
    private shore = false;
    private mirrored = false;
    private breath = Math.random() * 10;

    /** How far away this one is still worth drawing. */
    readonly sight: number;

    private readonly model: Object3D;
    private readonly middle: number;
    private readonly reach: number;
    private readonly waiting: (() => void)[] = [];
    awake = false;
    private first = 0;
    constructor(model: Object3D, clips: AnimationClip[], pace: number, middle = 0.95, reach = 1.7, sight = 170) {
        this.sight = sight;
        this.model = model;
        this.middle = middle;
        this.reach = reach;
        this.root = new Object3D();
        this.pace = pace;
        this.speed = pace;
        scene.add(this.root);
        this.mixer = new AnimationMixer(this.root);
        for (const c of clips) this.clips.set(c.name, c);
    }
    /** The body itself arrives a little later: copying everybody in the first frame would hold up the start. */
    wake(): void {
        if (this.awake) return;
        this.awake = true;
        const body = this.model.clone();
        this.root.add(body);
        body.traverse((o: Object3D): void => {
            if (!(o instanceof Mesh)) return;
            o.castShadow = true;
            o.receiveShadow = true;
            // Room for any pose, so those out of view cost nothing.
            if (o instanceof SkinnedMesh) o.boundingSphere = new Sphere(new Vector3(0, this.middle, 0), this.reach);
            const shapes = o.morphTargetDictionary, blink = shapes.get("blink");
            if (blink !== undefined && o.name !== "shade") {
                const parts = shapes.get("jaw") !== undefined;
                this.face = { mesh: o, blink, smile: shapes.get(parts ? "smileL" : "smile") ?? 0, talk: shapes.get(parts ? "jaw" : "talk") ?? 0, brow: shapes.get(parts ? "browL" : "brow") ?? -1, smile2: shapes.get("smileR") ?? -1, brow2: shapes.get("browR") ?? -1, wide: parts ? 0.55 : 1 };
            }
            this.meshes.push(o);
            if (o.name.startsWith("wear")) this.coats.set(o.name.slice(5), o);
        });
        if (body.getObjectByName("eyeL") !== undefined) {
            this.close = shine(body);
            if (this.temper !== undefined) this.mien = new Mien(body, this.temper, this.seed);
        }
        const start = this.current;
        this.current = "";
        for (const f of this.waiting) f();
        this.waiting.length = 0;
        if (start !== "") this.play(start, 0, this.first);
    }
    /** Does something now, or as soon as the body is there. */
    later(f: () => void): void {
        if (this.awake) f();
        else this.waiting.push(f);
    }
    /** Movements are only prepared when somebody first needs them; setting up all of them at once would hold up the start. */
    private action(name: string): AnimationAction | undefined {
        const c = this.clips.get(name);
        if (c === undefined) return undefined;
        const found = this.actions.get(name);
        if (found !== undefined) return found;
        const made = this.mixer.clipAction(c);
        this.actions.set(name, made);
        return made;
    }
    bone(name: string): Object3D {
        const b = this.root.getObjectByName(name);
        if (b === undefined) throw new Error("no bone " + name);
        return b;
    }
    private readonly gear = new Map<string, Object3D[]>();
    private readonly paces = new Map<string, number>();
    /** Things that belong to one movement ride on the bones that were solved with it, and only show while it plays. */
    equip(clip: string, a: Object3D | undefined, b?: Object3D): void {
        this.later(() => {
            const size = this.root.getObjectByName("figure")?.scale.x ?? 1, list: Object3D[] = [];
            for (const [bone, o] of [["propA", a], ["propB", b]] as [string, Object3D | undefined][]) {
                if (o === undefined) continue;
                // People are scaled to their height; tools keep their real size.
                o.scale.setScalar(1 / size);
                o.visible = this.current === clip;
                this.bone(bone).add(o);
                list.push(o);
            }
            this.gear.set(clip, list);
        });
    }
    /** What is carried in a movement: the first thing, or the second. */
    held(clip: string, which = 0): Object3D | undefined { return this.gear.get(clip)?.[which]; }
    /** Seconds into the movement that is playing. */
    clock(): number { return this.actions.get(this.current)?.time ?? 0; }
    /** Jumps to a second of the movement that is playing. */
    seek(t: number): void { const a = this.actions.get(this.current); if (a !== undefined) a.time = t; }
    /** Runs the movement slower, faster or backwards. */
    tempo(k: number): void { const a = this.actions.get(this.current); if (a !== undefined) a.timeScale = k; }
    /** Ground covered by a walking movement at its own tempo, metres a second. */
    setPace(clip: string, speed: number): void { this.paces.set(clip, speed); }
    has(clip: string): boolean { return this.clips.has(clip); }
    /** Blinks, and moves the mouth while talking. */
    live(dt: number, near: boolean): void {
        const f = this.face;
        if (f === undefined || !near || this.mien !== undefined) return;
        this.wink -= dt;
        if (this.wink < -0.16) this.wink = Math.random() < 0.15 ? 0.12 : 1.6 + Math.random() * 4.2;
        const shut = this.wink < 0 ? Math.sin((-this.wink / 0.16) * Math.PI) : 0;
        this.lid = shut;
        const m = f.mesh.morphTargetInfluences, says = spoken.has(this.current);
        this.breath += dt;
        // The mouth follows a real storyteller's voice: his own tale word for word, everybody else from wherever they are in it.
        let want = 0;
        if (says) {
            const at = (((this.current === "tell" ? TALE + this.clock() : this.breath * 0.96 + this.x * 7.3) * RATE) % speech.length + speech.length) % speech.length, i = Math.floor(at);
            want = speech[i] + (speech[(i + 1) % speech.length] - speech[i]) * (at - i);
        }
        this.jaw += (want - this.jaw) * Math.min(1, dt * 24);
        m[f.blink] = this.lid;
        const glad = laughing(this.current, this.clock());
        m[f.talk] = Math.min(1.9, this.jaw * 1.75 + glad * 0.55) * f.wide;
        m[f.smile] = this.mood + (says ? 0.12 : 0) + glad * (1.05 - this.mood);
        if (f.smile2 >= 0) m[f.smile2] = m[f.smile];
        // The brows go up with the words that matter; whoever is silent moves them a little now and then.
        this.brow = brows(this.brow, says ? this.jaw : 0.4 + 0.18 * Math.max(0, Math.sin(this.breath * 0.7 + this.x * 3.1)), dt);
        if (f.brow >= 0) m[f.brow] = Math.min(1, (says ? 0.3 : 0.12) + this.brow * 0.7 + glad * 0.4);
        if (f.brow2 >= 0) m[f.brow2] = m[f.brow];
    }
    /** Once the recording has been played in this picture: where the eyes go, and what the face does with it. */
    look(dt: number, around: Around): void {
        if (this.mien !== undefined && this.awake && this.root.visible && this.beside) this.mien.tick(dt, this.current, this.clock(), this.heading, around);
    }
    private beside = false;
    play(name: string, fade = 0.35, offset = 0): void {
        // Somebody who never learned this one does the nearest thing.
        if (!this.clips.has(name)) name = this.clips.has("rest") ? "rest" : this.clips.has("chat") ? "chat" : [...this.clips.keys()][0];
        if (this.current === name) return;
        if (!this.awake) {
            this.current = name;
            this.first = offset;
            return;
        }
        const next = this.action(name);
        if (next === undefined) throw new Error("no movement at all");
        const was = this.actions.get(this.current);
        for (const o of this.gear.get(this.current) ?? []) o.visible = false;
        for (const o of this.gear.get(name) ?? []) o.visible = true;
        this.current = name;
        next.reset().play();
        next.timeScale = 1;
        next.time = offset;
        if (was !== undefined && fade > 0) {
            was.fadeOut(fade);
            next.fadeIn(fade);
            // The coat is changed when the new movement has taken over half way.
            this.change = fade * 0.5;
        } else {
            if (was !== undefined) was.stop();
            this.change = 0;
            this.wear(name);
        }
    }
    stand(x: number, z: number, heading: number, y?: number): void {
        this.x = x;
        this.z = z;
        this.heading = heading;
        this.root.position.set(x, (y ?? walkHeight(x, z)) + this.lift, z);
        this.root.rotation.y = heading;
    }
    /** Eased aside by something in the way. */
    shift(dx: number, dz: number): void {
        this.x += dx;
        this.z += dz;
        this.root.position.x = this.x;
        this.root.position.z = this.z;
    }
    /** Steps toward a point; true on arrival. */
    toward(x: number, z: number, dt: number, close = 0.2): boolean {
        const dx = x - this.x, dz = z - this.z, d = Math.hypot(dx, dz);
        if (d < close) return true;
        const want = Math.atan2(dx, dz);
        let turn = want - this.heading;
        turn = Math.atan2(Math.sin(turn), Math.cos(turn));
        // Who hardly gets on turns slowly too.
        this.heading += turn * Math.min(1, dt * Math.min(5, 1.2 + this.speed * 4));
        this.drive = Math.min(1, this.drive + dt / 0.4);
        const go = Math.min(d, this.speed * this.drive * dt * Math.max(0.25, Math.cos(turn)));
        this.x += Math.sin(this.heading) * go;
        this.z += Math.cos(this.heading) * go;
        const y = walkHeight(this.x, this.z) + this.lift;
        this.root.position.set(this.x, this.root.position.y + (y - this.root.position.y) * Math.min(1, dt * 12), this.z);
        this.root.rotation.y = this.heading;
        const a = this.actions.get(this.current);
        if (a !== undefined) a.timeScale = (this.speed * Math.max(0.55, this.drive)) / (this.paces.get(this.current) ?? this.pace);
        return false;
    }
    /** The last half step after the legs have decided to stop. */
    coast(dt: number): void {
        if (this.drive <= 0) return;
        this.drive = Math.max(0, this.drive - dt / 0.32);
        const go = this.speed * this.drive * dt;
        this.x += Math.sin(this.heading) * go;
        this.z += Math.cos(this.heading) * go;
        this.root.position.set(this.x, walkHeight(this.x, this.z) + this.lift, this.z);
    }
    turnTo(heading: number, dt: number): void {
        const t = Math.atan2(Math.sin(heading - this.heading), Math.cos(heading - this.heading));
        this.heading += t * Math.min(1, dt * 4);
        this.root.rotation.y = this.heading;
    }
    /** Far figures drop their shadows, then vanish. */
    tend(eye: Vector3, dt: number): void {
        if (!this.awake) return;
        if (this.change > 0) {
            this.change -= dt;
            if (this.change <= 0) this.wear(this.current);
        }
        const d = Math.hypot(this.root.position.x - eye.x, this.root.position.z - eye.z);
        const seen = !this.hidden && d < this.sight;
        if (this.root.visible !== seen) this.root.visible = seen;
        this.live(dt, seen && d < 26);
        this.beside = seen && d < 26;
        for (const m of this.close) if (m.visible !== d < 14) m.visible = d < 14;
        const cast = d < 52, fine = d < 24;
        // The river only shows those who stand near it.
        this.check -= dt;
        if (this.check < 0) {
            this.check = 0.7 + 0.6 * Math.random();
            this.shore = Math.abs(riverDistance(this.root.position.x, this.root.position.z)) < 17;
        }
        const glass = this.shore && d < 90;
        for (const m of this.meshes) {
            // Clothes carry a figure's shadow; bare hands and faces only matter close by.
            const c = m.name === "skin" || m.name === "face" ? fine : m.name === "eyes" || m.name === "shade" || m.name.startsWith("film") ? false : cast;
            if (m.castShadow !== c) m.castShadow = c;
        }
        if (glass !== this.mirrored) {
            this.mirrored = glass;
            for (const m of this.meshes) if (glass) m.layers.enable(LAYER_MIRROR); else m.layers.disable(LAYER_MIRROR);
        }
    }
}

/** Walks a loop of stops, pausing to do things at some of them. */
export class Route {
    private at: number;
    private waiting = 0;
    readonly actor: Actor;
    private readonly stops: Stop[];
    private readonly gait: string;
    private readonly still: string;
    private readonly smooth: number;
    onStop: (act: string) => void = () => undefined;
    constructor(actor: Actor, stops: Stop[], gait: string, start: number, close = 0.5, still = "idle") {
        this.still = still;
        this.actor = actor;
        this.stops = stops;
        this.gait = gait;
        this.at = (start + 1) % stops.length;
        this.smooth = close;
        const a = stops[start], b = stops[this.at];
        actor.stand(a.x, a.z, Math.atan2(b.x - a.x, b.z - a.z));
        actor.play(gait, 0, (start * 0.37) % 1);
    }
    /** Is the next stop across the bridge from here? */
    heading(): boolean {
        const s = this.stops[this.at];
        return Math.abs(s.z + 22) < 2.5 && Math.abs(s.x - 2.5) < 12.5;
    }
    /** Seconds somebody goes on waiting after the reason for it has gone: without it they changed between walking and standing with every small step. */
    patience = 0;
    private stopped = false;
    pause(on: boolean): void {
        if (on === this.stopped) return;
        this.stopped = on;
        this.actor.play(on ? this.still : this.gait, 0.4);
    }
    move(dt: number): void {
        const s = this.stops[this.at];
        if (this.waiting > 0) {
            this.waiting -= dt;
            this.actor.coast(dt);
            if (s.face !== undefined) this.actor.turnTo(s.face, dt);
            if (this.waiting <= 0) {
                if (s.act !== undefined) this.onStop("after:" + s.act);
                this.at = (this.at + 1) % this.stops.length;
                this.actor.play(this.gait);
            }
            return;
        }
        const pause = s.wait ?? 0;
        if (this.actor.toward(s.x, s.z, dt, pause > 0 ? this.actor.speed * 0.17 : this.smooth)) {
            if (pause > 0) {
                this.waiting = pause;
                this.actor.play(s.clip ?? this.still);
                if (s.act !== undefined) this.onStop(s.act);
            } else this.at = (this.at + 1) % this.stops.length;
        }
    }
}

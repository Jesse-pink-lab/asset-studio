// A face that lives: what somebody looks at, what crosses their face, how the mouth follows the voice, and the small things people do while they do nothing.
// The recording keeps the body. Only the eyes, the face, a little of head and neck and the breath are added on top of it.
// The order of an expression (eyes first, then brows, then mouth; the mouth goes first when it fades), one stronger side of the face, the choice of small acts by a table
// of numbers for each temper and never the same act twice running come from huy/ of "Nobody" (https://github.com/EddizEge/nobody, Copyright (c) 2026 Ediz Ege Mercan,
// MIT licence: LICENSES/nobody.txt). The sixteen movements of the face are scanned people's (art/codes.py).
import { Mesh, Object3D, Quaternion, Vector3 } from "three";
import { Aim, bell, clamp, dice, ease, Gaze, turned } from "./gaze";
import { RATE, shut, speech, TALE, wide } from "./speech";

/** In the order of art/codes.py. */
const CODES = ["blink", "down", "up", "browIn", "browL", "browR", "frown", "squint", "smileL", "smileR", "sad", "press", "pucker", "lip", "jaw", "wide"] as const;
type Code = (typeof CODES)[number];
type Mix = Partial<Record<Code | "roll" | "nod" | "sigh", number>>;
const N = CODES.length, ROLL = N, NOD = N + 1, SIGH = N + 2, ALL = N + 3;
/** How quickly each of them follows (1/s): lids at once, brows and mouth a little later, the head slowly. */
const QUICK: number[] = CODES.map((c): number => (c === "blink" || c === "down" || c === "up" ? 26 : c === "jaw" || c === "press" || c === "wide" || c === "pucker" || c === "lip" ? 30 : c === "smileL" || c === "smileR" || c === "sad" ? 11 : 17)).concat([6, 7, 5]);
const slot = (k: string): number => (k === "roll" ? ROLL : k === "nod" ? NOD : k === "sigh" ? SIGH : (CODES as readonly string[]).indexOf(k));

/** One table of numbers makes one character. */
export type Temper = {
    /** Strength of everything the face does. */ mimic: number;
    /** Seconds between two blinks. */ blink: number;
    /** The stronger side of the face (1 left, -1 right), and the share of the other. */ side: number; other: number;
    /** How the face rests. */ rest: Mix;
    /** What a sentence may be told with, and how often. */ tones: Record<string, number>;
    /** What is done in a pause, and how often. */ acts: Record<string, number>;
    /** Says nothing: no voice to follow, longer between two small acts. */ quiet?: boolean;
    /** How much they like to look at people, at their own hands, into the air, at whoever plays. */ people: number; hands: number; air: number; player: number;
};
/** Quick to smile, fond of suspense, watches how his listeners take it. */
export const TELLER: Temper = {
    mimic: 1.1, blink: 4.3, side: 1, other: 0.8, rest: { smileL: 0.20, smileR: 0.14, browL: 0.22, browR: 0.18, browIn: 0.24, up: 0.48 },
    tones: { wonder: 1.2, doubt: 0.8, delight: 1.4, grave: 0.45, secret: 0.7, plain: 0.6 }, acts: { swallow: 0.8, lips: 1, sigh: 0.7, grin: 1.2, brows: 1, nod: 0.8, corner: 0.7 },
    people: 1, hands: 1.9, air: 0.6, player: 0.7,
};
/** Says little. He looks at the weather, the beasts and the next piece of work; when something pleases him, one corner of the mouth tells. */
export const FARMER: Temper = {
    quiet: true, mimic: 0.7, blink: 5.2, side: -1, other: 0.85, rest: { browIn: 0.32, browL: 0.20, browR: 0.17, smileL: 0.24, smileR: 0.24, frown: -0.25, squint: 0.08, up: 0.26 },
    tones: { plain: 1 }, acts: { swallow: 0.7, lips: 0.6, sigh: 0.9, corner: 1, brows: 0.5, nod: 0.25 },
    people: 0.5, hands: 0.3, air: 1.4, player: 0.9,
};
/** Whole looks, as mixtures of the sixteen. */
const TONES: Record<string, Mix> = {
    wonder: { browIn: 0.42, browL: 0.55, browR: 0.55, up: 0.16, jaw: 0.05, nod: 1.2 },
    doubt: { browL: 1.0, browR: 0.1, frown: 0.3, squint: 0.16, sad: 0.2, roll: 3.5 },
    delight: { smileL: 0.75, smileR: 0.75, squint: 0.22, browL: 0.25, browR: 0.25, roll: -1.5 },
    grave: { frown: 0.75, browIn: 0.4, sad: 0.35, nod: -2.0 },
    secret: { squint: 0.36, frown: 0.28, browIn: 0.35, pucker: 0.12, nod: -1.5, roll: 2 },
    plain: { browL: 0.15, browR: 0.15 },
};
/** Small acts: [what, how much, begins, comes in, stays, goes out] in seconds. */
const ACTS: Record<string, [string, number[]][]> = {
    swallow: [["press", [0.55, 0, 0.18, 0.12, 0.3]], ["nod", [-1.4, 0.1, 0.25, 0.1, 0.45]], ["sad", [0.15, 0.05, 0.2, 0.15, 0.3]]],
    lips: [["press", [0.95, 0, 0.25, 0.35, 0.4]], ["smileL", [0.18, 0.1, 0.25, 0.4, 0.5]], ["smileR", [0.14, 0.12, 0.25, 0.4, 0.5]]],
    sigh: [["sigh", [1.0, 0, 0.55, 0.12, 1.1]], ["browIn", [0.35, 0.15, 0.4, 0.3, 0.7]], ["pucker", [0.3, 0.75, 0.2, 0.25, 0.4]], ["jaw", [0.07, 0.7, 0.2, 0.3, 0.4]]],
    grin: [["squint", [0.30, 0, 0.3, 0.8, 0.8]], ["smileL", [0.95, 0.09, 0.4, 0.75, 0.75]], ["smileR", [0.75, 0.12, 0.42, 0.7, 0.75]], ["browL", [0.25, 0.05, 0.3, 0.4, 0.6]], ["roll", [-2.2, 0.1, 0.5, 0.6, 0.9]]],
    brows: [["browL", [0.62, 0, 0.18, 0.42, 0.45]], ["browR", [0.54, 0.03, 0.18, 0.4, 0.45]], ["browIn", [0.34, 0.02, 0.2, 0.38, 0.45]], ["up", [0.16, 0.02, 0.15, 0.4, 0.4]], ["nod", [1.2, 0.05, 0.25, 0.3, 0.5]]],
    nod: [["nod", [-3.2, 0, 0.26, 0.04, 0.34]], ["nod", [-2.1, 0.55, 0.24, 0.03, 0.36]], ["squint", [0.25, 0, 0.3, 0.7, 0.5]], ["press", [0.25, 0.1, 0.3, 0.6, 0.4]]],
    corner: [["smileL", [0.6, 0, 0.3, 0.4, 0.5]], ["press", [0.3, 0.05, 0.3, 0.35, 0.4]], ["browL", [0.45, 0.02, 0.22, 0.45, 0.5]], ["roll", [2.4, 0, 0.45, 0.4, 0.8]]],
};
type Trace = { k: number; much: number; t0: number; a: number; b: number; c: number };

/** Whom and what somebody could look at now. */
export type Around = { faces: Vector3[]; player: Vector3 | undefined };
type Kind = "face" | "crowd" | "hand" | "air" | "player";
/** Nobody picks something to look at that lies further than so many degrees from where the head already points: eyes and head together would have to strain for it. */
const REACH = 29;

/** Seconds of the voice that have sound, sentence by sentence. */
const SAID = ((): [number, number][] => {
    const out: [number, number][] = [], n = speech.length;
    let from = -1, quiet = 0;
    for (let i = 0; i <= n; i++) {
        const loud = i < n && (speech[i] + speech[(i + 1) % n] + speech[(i + n - 1) % n]) / 3 > 0.17;
        if (loud) { if (from < 0) from = i; quiet = 0; }
        else if (from >= 0 && (++quiet > 7 || i === n)) { out.push([from / RATE, (i - quiet + 1) / RATE]); from = -1; }
    }
    return out;
})();
const sound = (a: number[], t: number): number => { const n = a.length, x = (((t * RATE) % n) + n) % n, i = Math.floor(x); return a[i] + (a[(i + 1) % n] - a[i]) * (x - i); };

type Kept = { bone: Object3D; base: Quaternion; wrote: Quaternion };
export class Mien {
    readonly gaze: Gaze;
    /** What the eyes are on, for tests. */
    looking: Kind = "crowd";
    private readonly face: Mesh;
    private readonly shade: Mesh | undefined;
    private readonly slots: number[];
    private readonly shades: number[];
    private readonly eyeL: Object3D;
    private readonly eyeR: Object3D;
    private readonly hands: Object3D[];
    private readonly kept: Record<string, Kept> = {};
    private readonly temper: Temper;
    private readonly r: () => number;
    private readonly x = new Float64Array(ALL);
    private readonly v = new Float64Array(ALL);
    private readonly want = new Float64Array(ALL);
    private readonly traces: Trace[] = [];
    private t = 0;
    private sentence = -1;
    private speaking = false;
    private tone: number[];
    private readonly tones = new Map<string, number[]>();
    private readonly atRest: number[];
    private strength = 1;
    private accent = 0;
    private lastAct = "";
    private actAt = 1.5;
    private readonly aim: Aim = { at: new Vector3(), size: 0.03, face: true };
    private who = -1;
    private until = 0;
    private playerAt = -9;
    private readonly air = new Vector3();
    private readonly handWas = new Vector3();
    private handSpeed = 0;
    private readonly eyes = new Vector3();
    private readonly other = new Vector3();
    private readonly headQ = new Quaternion();
    private readonly size: number;
    private readonly apart: number;
    private readonly spare = new Vector3();
    constructor(root: Object3D, temper: Temper, seed: number) {
        this.temper = temper;
        // Mixtures as rows of numbers, the stronger side of this face already in them.
        const row = (m: Mix): number[] => {
            const out: number[] = new Array<number>(ALL).fill(0);
            for (const [c, q] of Object.entries(m)) if (q !== undefined) out[slot(c)] += q * (c.endsWith("L") ? (temper.side > 0 ? 1 : temper.other) : c.endsWith("R") ? (temper.side > 0 ? temper.other : 1) : 1);
            return out;
        };
        this.atRest = row(temper.rest);
        for (const [n, m] of Object.entries(TONES)) this.tones.set(n, row(m));
        this.tone = row({});
        this.r = dice(seed ^ 0x4855);
        this.gaze = new Gaze(seed, temper.blink);
        const get = (n: string): Object3D => { const o = root.getObjectByName(n); if (o === undefined) throw new Error("no " + n); return o; };
        const face = get("face"), shade = root.getObjectByName("shade");
        if (!(face instanceof Mesh)) throw new Error("no face");
        this.face = face;
        this.shade = shade instanceof Mesh ? shade : undefined;
        const a = face.morphTargetDictionary, b = this.shade?.morphTargetDictionary;
        this.slots = CODES.map((c) => a.get(c) ?? -1);
        this.shades = CODES.map((c) => b?.get(c) ?? -1);
        this.eyeL = get("eyeL");
        this.eyeR = get("eyeR");
        this.hands = [get("handR"), get("handL")];
        for (const n of ["head", "neck", "chest2", "clavL", "clavR"]) { const o = get(n); this.kept[n] = { bone: o, base: o.quaternion.clone(), wrote: new Quaternion(9, 9, 9, 9) }; }
        this.size = get("figure").scale.x;
        this.apart = Math.abs(this.eyeL.position.x - this.eyeR.position.x) * 0.5 * this.size;
    }
    /** The recording's own turn of a bone: what the mixer wrote, or what it was before we added to it. */
    private recorded(n: string): Kept {
        const k = this.kept[n], q = k.bone.quaternion, w = k.wrote;
        if (Math.abs(q.x - w.x) + Math.abs(q.y - w.y) + Math.abs(q.z - w.z) + Math.abs(q.w - w.w) > 1e-6) k.base.copy(q);
        else q.copy(k.base);
        return k;
    }
    private add(k: Kept, extra: Quaternion): void { k.bone.quaternion.copy(k.base).multiply(extra); k.wrote.copy(k.bone.quaternion); }
    /** Another way of resting than the table's, for choosing one: "browIn=0.2,frown=-0.1". */
    settle(rest: string): void {
        this.atRest.fill(0);
        for (const q of rest.split(",")) { const [k, v] = q.split("="); this.atRest[slot(k)] = Number(v); }
    }
    /** Begins one of the small acts, never quite the same twice. */
    act(name: string): void {
        const r = this.r, big = this.temper.mimic * Math.exp(0.16 * bell(r)), slow = clamp(Math.exp(0.14 * bell(r)), 0.8, 1.3), m = this.temper.side;
        for (const [k, q] of ACTS[name]) {
            const [much, at, a, b, c] = q;
            // The table is written for somebody whose left side is the stronger one.
            const key = m > 0 ? k : k.endsWith("L") ? k.slice(0, -1) + "R" : k.endsWith("R") ? k.slice(0, -1) + "L" : k;
            this.traces.push({ k: slot(key), much: much * big * (k === "roll" ? m : 1), t0: this.t + at * slow, a: a * slow, b: b * slow * (0.85 + 0.3 * r()), c: c * slow });
        }
        this.lastAct = name;
    }
    private pick(from: Record<string, number>, not = ""): string {
        let sum = 0;
        for (const [k, w] of Object.entries(from)) if (k !== not) sum += w;
        let q = this.r() * sum;
        for (const [k, w] of Object.entries(from)) if (k !== not && (q -= w) < 0) return k;
        return Object.keys(from)[0];
    }
    /** What to look at next: people more than anything while a sentence ends, the air or the own hand while one begins, and always something the recorded head is already turned to. */
    private choose(a: Around, begins: boolean): void {
        const r = this.r, p = this.temper, head = this.spare.set(0, 0, 1).applyQuaternion(this.headQ).clone(), fits = (q: Vector3, room = 16): number => { const d = q.clone().sub(this.eyes).angleTo(head) * 57.3; return d > REACH ? 0 : Math.exp(-((d / room) ** 2)); };
        const list: [Kind, number, number][] = [], hand = this.hands[0].getWorldPosition(new Vector3());
        a.faces.forEach((f, i) => list.push(["face", i, p.people * (begins ? 0.5 : 1.5) * fits(f) * (this.looking === "face" && this.who === i ? 0.35 : 1)]));
        list.push(["crowd", 0, p.people * (begins ? 0.25 : 0.55) * (this.looking === "crowd" ? 0.6 : 1)]);
        if (this.speaking) list.push(["hand", 0, p.hands * clamp(this.handSpeed * 1.8, 0.15, 1.3) * fits(hand, 24)]);
        list.push(["air", 0, p.air * (begins ? 1.3 : this.speaking ? 0.12 : 0.4) * (this.looking === "air" ? 0.1 : 1)]);
        if (a.player !== undefined && this.t - this.playerAt > 5) list.push(["player", 0, p.player * (begins ? 0.3 : 1.1) * fits(a.player)]);
        let sum = 0;
        for (const q of list) sum += q[2];
        let q = r() * sum, got = list[list.length - 1];
        for (const c of list) if ((q -= c[2]) < 0) { got = c; break; }
        this.looking = got[0];
        this.who = got[1];
        this.gaze.strain = -0.3;      // time to get there
        const stay: Record<Kind, [number, number]> = { face: [1.4, 3.2], crowd: [0.8, 1.9], hand: [0.45, 1.0], air: [0.5, 1.15], player: [1.0, 2.1] }, [lo, hi] = stay[this.looking];
        this.until = this.t + lo + (hi - lo) * r();
        if (this.looking === "player") this.playerAt = this.until;
        if (this.looking === "crowd" || this.looking === "air") {
            // Others who listen stand where his head already points; thoughts are found beside or above them.
            const thought = this.looking === "air", side = (thought ? 13 + 9 * r() : 9 * r()) * (r() < 0.5 ? -1 : 1), up = thought ? (r() < 0.5 ? 2 + 5 * r() : -8 - 8 * r()) : -1 + 4 * bell(r) * 0.5, y = Math.atan2(head.x, head.z) + side / 57.3, e = clamp(Math.asin(clamp(head.y, -1, 1)) * 0.4 + up / 57.3, -0.42, 0.34), far = thought ? 1.7 : 2.6;
            this.air.set(this.eyes.x + Math.sin(y) * Math.cos(e) * far, this.eyes.y + Math.sin(e) * far, this.eyes.z + Math.cos(y) * Math.cos(e) * far);
        }
    }
    private follow(a: Around): Aim {
        const m = this.aim;
        m.face = this.looking === "face" || this.looking === "crowd" || this.looking === "player";
        m.size = this.looking === "hand" ? 0.05 : 0.02;
        if (this.looking === "face" && a.faces[this.who] !== undefined) m.at.copy(a.faces[this.who]);
        else if (this.looking === "hand") { this.hands[0].getWorldPosition(m.at); }
        else if (this.looking === "player" && a.player !== undefined) m.at.copy(a.player);
        else m.at.copy(this.air);
        return m;
    }
    /** After the recording has been played: clip and clock say which movement and where in it, body which way they face. */
    tick(dt: number, clip: string, clock: number, body: number, a: Around): void {
        const r = this.r, p = this.temper, w = this.want;
        this.t += dt;
        const head = this.recorded("head"), neck = this.recorded("neck"), chest = this.recorded("chest2"), cl = this.recorded("clavL"), cr = this.recorded("clavR");
        this.eyeL.getWorldPosition(this.eyes);
        this.eyeR.getWorldPosition(this.other);
        this.eyes.add(this.other).multiplyScalar(0.5);
        head.bone.getWorldQuaternion(this.headQ);
        this.hands[0].getWorldPosition(this.spare);
        const moved = this.spare.distanceTo(this.handWas) / Math.max(dt, 0.001);
        this.handWas.copy(this.spare);
        if (moved < 8) this.handSpeed += (moved - this.handSpeed) * Math.min(1, dt * 8);
        // ---- The voice
        const at = clip === "tell" ? TALE + clock : this.t, all = speech.length / RATE, now = ((at % all) + all) % all;
        let k = -1, next = 9;
        for (let i = 0; i < SAID.length && p.quiet !== true; i++) { if (now >= SAID[i][0] - 0.06 && now < SAID[i][1]) k = i; const d = SAID[i][0] - now; if (d > 0 && d < next) next = d; }
        this.speaking = k >= 0;
        const loud = sound(speech, now + 0.04), broad = sound(wide, now + 0.05), met = sound(shut, now + 0.03);
        if (k !== this.sentence) {
            if (k >= 0) {
                // A new sentence: a new way of telling it, and for a moment the eyes go off to find the words.
                this.tone = this.tones.get(this.pick(p.tones))!;
                this.strength = 0.55 + 0.55 * r();
                if (r() < 0.72) this.choose(a, true);
            } else {
                this.actAt = this.t + 0.12 + 0.3 * r();
                if (this.looking !== "face" && this.looking !== "player") { this.looking = "crowd"; this.choose(a, false); }
                if (r() < 0.4) this.gaze.blink();
            }
            this.sentence = k;
        }
        const left = k >= 0 ? SAID[k][1] - now : 9;
        // The last words are always said to somebody.
        // And when the body has turned away from what he looks at, he lets it go.
        if (this.t > this.until || this.gaze.strain > 0.2 || (left < 0.55 && (this.looking === "air" || this.looking === "hand"))) this.choose(a, false);
        if (k < 0 && this.t > this.actAt) {
            this.act(this.pick(p.acts, this.lastAct));
            this.actAt = this.t + (p.quiet === true ? 3.2 + 3.6 * r() : 1.9 + 1.6 * r());
        }
        // ---- What the face should do now
        for (let i = 0; i < ALL; i++) w[i] = this.atRest[i];
        this.accent += ((k >= 0 ? clamp((loud - 0.45) * 1.7) : 0) - this.accent) * Math.min(1, dt * (loud > this.accent ? 10 : 3));
        const told = p.mimic * this.strength * (k >= 0 ? 0.55 + 0.65 * this.accent : 0.35), tone = this.tone;
        for (let i = 0; i < ALL; i++) w[i] += tone[i] * told;
        w[4] += 0.22 * this.accent * p.mimic; w[5] += 0.18 * this.accent * p.mimic; w[3] += 0.09 * this.accent;
        w[NOD] -= 1.1 * this.accent;
        for (let i = this.traces.length - 1; i >= 0; i--) {
            const q = this.traces[i], s = this.t - q.t0;
            if (s > q.a + q.b + q.c) { this.traces.splice(i, 1); continue; }
            if (s > 0) w[q.k] += q.much * (s < q.a ? ease(s / q.a) : s < q.a + q.b ? 1 - 0.12 * ease((s - q.a) / q.b) : 0.88 * (1 - ease((s - q.a - q.b) / q.c)));
        }
        // The mouth follows the voice: loud opens it, the vowel draws it wide or round, m, b and p close it.
        const say = k >= 0 ? 1 : 0, open = clamp(loud, 0, 1.1) * say * (1 - 0.92 * met);
        w[14] += 0.58 * Math.pow(open, 1.15) * (1 - 0.35 * Math.max(0, -broad)) * (1 + 0.45 * Math.min(1, w[8]));      // who smiles while speaking still opens the mouth
        w[15] += 0.20 * Math.max(0, broad) * Math.min(1, open * 2);
        w[12] += 0.95 * Math.max(0, -broad) * Math.min(1, open * 2.2);
        // The stronger side of the mouth does a little more, as in everybody who talks at length.
        w[p.side > 0 ? 8 : 9] += 0.10 * Math.max(0, broad) * open;
        w[13] += 0.05 * open + 0.05 * Math.max(0, broad) * open;
        w[11] += 1.0 * met * say;
        // Breath: a quick one before every sentence, given back while speaking.
        const draw = next < 0.42 && k < 0 ? ease(1 - next / 0.42) : 0, held = k >= 0 ? 0.75 * clamp(left / 1.6) : 0;
        w[SIGH] += Math.max(draw, held) * 0.75 + (k < 0 && next > 0.42 ? 0.22 + 0.22 * Math.sin(this.t * 1.7) : 0);
        w[14] += 0.075 * draw;
        for (let i = 2; i < ALL; i++) {
            const o = QUICK[i];
            this.v[i] += (o * o * (w[i] - this.x[i]) - 2 * o * this.v[i]) * Math.min(dt, 1 / 40);
            this.x[i] += this.v[i] * Math.min(dt, 1 / 40);
        }
        // ---- The eyes
        const g = this.gaze;
        g.tick(dt, this.follow(a), this.eyes, this.headQ, body, this.apart);
        this.eyeL.quaternion.copy(turned(g.left.yaw, g.left.pitch));
        this.eyeR.quaternion.copy(turned(g.right.yaw, g.right.pitch));
        const pitch = g.left.pitch, down = clamp(-pitch / 22, 0, 1.05), up = clamp((pitch + 1) / 9, 0, 1.1);
        // ---- Head, neck and chest, on top of the recording
        const yaw = g.headYaw, tip = g.headPitch + this.x[NOD];
        this.add(neck, turned(yaw * 0.4, tip * 0.4));
        this.roll.setFromAxisAngle(Z, (-this.x[ROLL] / 57.3) * 0.7);
        this.add(head, turned(yaw * 0.6, tip * 0.6).multiply(this.roll));
        const lift = this.x[SIGH];
        this.add(chest, turned(0, 1.5 * lift));
        this.add(cl, this.roll.setFromAxisAngle(Z, (2.0 * lift) / 57.3));
        this.add(cr, this.roll.setFromAxisAngle(Z, (-2.0 * lift) / 57.3));
        // ---- Into the shapes
        const f = this.face.morphTargetInfluences, s = this.shade?.morphTargetInfluences;
        for (let i = 0; i < N; i++) {
            let q = i === 0 ? g.shut * (1 - 0.55 * Math.min(1, down)) : i === 1 ? down : i === 2 ? Math.min(0.95, up + clamp(this.x[2], 0, 0.9) * (1 - down)) * (1 - g.shut) : clamp(this.x[i], i === 14 || i === 11 ? 0 : -0.25, 1.15);
            // Lids that are nearly shut have no way left to be squeezed, and the brow does not press on them.
            if (i === 7) q *= 1 - 0.75 * g.shut - 0.25 * Math.min(1, down);
            if (i === 6) q *= 1 - 0.6 * g.shut - 0.25 * Math.min(1, down);
            if (this.slots[i] >= 0) f[this.slots[i]] = q;
            if (s !== undefined && this.shades[i] >= 0) s[this.shades[i]] = q;
        }
    }
    private readonly roll = new Quaternion();
}
const Z = new Vector3(0, 0, 1);

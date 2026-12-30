// The eyes of one person: they rest on something, jump to the next thing, follow what moves and blink. A shorter version of goz/bakis.ts from "Nobody"
// (https://github.com/EddizEge/nobody, Copyright (c) 2026 Ediz Ege Mercan, MIT licence: LICENSES/nobody.txt). From there: how long a jump of the eyes takes and how it
// speeds up, the course of a blink, how far the lids go with the eye, the head that follows a moment later with a small share, and the small jumps while the eyes rest.
// New here: the eyes hold on to a point in the world, so whatever the recorded body does, they stay on it, as real ones do.
import { Quaternion, Vector3 } from "three";

const DEG = 180 / Math.PI;
export const clamp = (x: number, a = 0, b = 1): number => (x < a ? a : x > b ? b : x);
export const ease = (x: number): number => { const t = clamp(x); return t * t * (3 - 2 * t); };
/** Chance with a seed: the same person does the same things every time the game starts. */
export function dice(seed: number): () => number {
    let a = seed >>> 0;
    return () => {
        a = (a + 0x6d2b79f5) >>> 0;
        let t = Math.imul(a ^ (a >>> 15), 1 | a);
        t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
}
export const bell = (r: () => number): number => Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(2 * Math.PI * r());

/** Between the line of sight and the axis of the pupil, degrees: outwards, and down (with this face's own lids, which were photographed over a slightly lowered eye). */
const OUT = 3.6, LOW = 2.6;
/** How far eyes go in the head before people rather turn it, degrees aside and down. */
const ASIDE = 18, DOWN = 19;
/** Seconds a jump of so many degrees takes. */
export const jumpTime = (deg: number): number => Math.min(125, 27 + 2.4 * deg) / 1000;
/** How much of the way is done after this share of the time: fast off, slower to land. */
const PATH = ((): Float32Array => {
    const n = 64, t = new Float32Array(n + 1);
    for (let i = 1; i <= n; i++) { const q = (i - 0.5) / n; t[i] = t[i - 1] + Math.pow(q, 1.05) * Math.pow(1 - q, 1.55); }
    for (let i = 0; i <= n; i++) t[i] /= t[n];
    return t;
})();
const path = (u: number): number => { const x = clamp(u) * 64, i = Math.min(63, Math.floor(x)); return PATH[i] + (PATH[i + 1] - PATH[i]) * (x - i); };
/** How far shut the lids are, so many seconds into a blink: shut in 0.13 s, open again more slowly. */
export function blinkPath(t: number): number {
    const down = 0.134;
    if (t <= 0) return 0;
    if (t < down) { const u = t / down; return u * u * (1.95 - 0.95 * u); }
    const s = (t - down) / 0.064;
    return s > 7.5 ? 0 : (1 + 0.5 * s) * Math.exp(-s);
}

/** What somebody can look at: a place that may move, and how large it is (metres), for the small steps of the eyes on it. A face is read from eye to eye to mouth. */
export type Aim = { at: Vector3; size: number; face: boolean };

export class Gaze {
    /** Eyes in the head: degrees to the left and up. */
    readonly left = { yaw: 0, pitch: 0 };
    readonly right = { yaw: 0, pitch: 0 };
    /** What the head adds to its recording, degrees to the left and up. */
    headYaw = 0;
    headPitch = 0;
    /** 0 open .. 1 shut. */
    shut = 0;
    /** For how many seconds what they look at has been out of their reach. */
    strain = 0;
    /** The eyes are on their way somewhere else. */
    jumping = false;
    private readonly spot = new Vector3(0, 0, 0);
    private readonly old = new Vector3();
    private readonly rest = new Vector3();
    private fresh = true;
    private since = 9;
    private span = 0.05;
    private fix: Vector3 | undefined;
    private fixAt = 0;
    private step = 0.5;
    private yawSpeed = 0;
    private pitchSpeed = 0;
    private readonly late: number[] = [];
    private blinkAt = -1;
    private nextBlink: number;
    private lastBlink = 0;
    private t = 0;
    private driftX = 0;
    private driftY = 0;
    private readonly r: () => number;
    private readonly pace: number;
    private readonly to = new Vector3();
    private readonly now = new Vector3();
    private readonly dir = new Vector3();
    private readonly q = new Quaternion();
    /** pace: seconds between two blinks, on average. */
    constructor(seed: number, pace: number) {
        this.r = dice(seed ^ 0xba515);
        this.pace = pace;
        this.nextBlink = 0.6 + this.r() * pace;
    }
    blink(): void {
        if (this.blinkAt >= 0 || this.t - this.lastBlink < 0.45) return;
        this.blinkAt = this.t;
        this.lastBlink = this.t;
        // One in eight is a double blink.
        this.nextBlink = this.t + (this.r() < 0.12 ? 0.42 + 0.15 * this.r() : this.pace * Math.exp(0.55 * bell(this.r) - 0.15));
    }
    private leap(to: Vector3, eyes: Vector3): void {
        const deg = angle(this.spot, to, eyes);
        if (deg < 0.15) return;
        this.old.copy(this.now);
        this.span = jumpTime(deg);
        this.since = 0;
        // A long jump lands a little short, and a second small one puts it right.
        if (deg > 6) {
            this.spot.copy(this.now).lerp(to, 0.94 + 0.03 * this.r());
            this.fix = (this.fix ?? new Vector3()).copy(to);
            this.fixAt = this.t + this.span + 0.14;
        } else {
            this.spot.copy(to);
            this.fix = undefined;
        }
        // Long jumps like to take a blink along, but not one straight after another: looking down and up again he seemed to fall asleep.
        if (deg > 18 && this.t - this.lastBlink > 1.6 && this.r() < 0.6) this.blink();
    }
    /** eyes: the point between the two; head: how the recording holds the head now; body: which way the body faces (radians); apart: half the distance between the eyes, metres. */
    tick(dt: number, aim: Aim, eyes: Vector3, head: Quaternion, body: number, apart: number): void {
        const r = this.r;
        this.t += dt;
        this.since += dt;
        // ---- Where on the thing they rest: small steps, a quarter to three quarters of a second each.
        this.step -= dt;
        if (this.step < 0) {
            this.step = (0.24 + 0.55 * r() * r() + 0.1 * r()) * (aim.face ? 1 : 1.3);
            const k = Math.floor(3 * r());
            if (aim.face) this.rest.set(k === 2 ? 0 : (k * 2 - 1) * 0.031, k === 2 ? -0.062 : 0.002, 0).addScaledVector(this.dir.set(bell(r), bell(r), 0), 0.004);
            else this.rest.set(bell(r), bell(r) * 0.7, bell(r)).multiplyScalar(aim.size * 0.35);
        }
        this.to.copy(aim.at).add(this.rest);
        if (this.fresh) { this.fresh = false; this.spot.copy(this.to); this.now.copy(this.to); }
        const off = angle(this.spot, this.to, eyes);
        this.jumping = this.since < this.span;
        if (!this.jumping) {
            if (this.fix !== undefined) { if (this.t > this.fixAt) { if (off < 4) this.leap(this.to, eyes); this.fix = undefined; } }
            else if (off > 0.5 && this.since > 0.2) {
                // What moves slowly is followed; anything further off is jumped to.
                if (off < 2.2 && !aim.face) this.spot.lerp(this.to, 1 - Math.exp(-dt / 0.07));
                else this.leap(this.to, eyes);
            } else this.spot.lerp(this.to, 1 - Math.exp(-dt / 0.12));
        }
        if (this.since < this.span) this.now.copy(this.old).lerp(this.spot, path(this.since / this.span));
        else this.now.copy(this.spot);
        // ---- The head takes a small share, a moment after the eyes, on top of what the recording does.
        this.dir.copy(this.now).sub(eyes);
        const far = Math.max(0.25, this.dir.length());
        // Seen from the head as it is really held: somebody who tilts it to one side looks up or down when he looks aside.
        this.to.copy(this.dir).applyQuaternion(this.q.copy(head).invert());
        this.late.push(Math.atan2(this.to.x, this.to.z) * DEG, Math.atan2(this.to.y, Math.hypot(this.to.x, this.to.z)) * DEG);
        const hold = Math.max(1, Math.round(0.05 / Math.max(dt, 0.004))) * 2;
        while (this.late.length > hold) this.late.splice(0, 2);
        // Nearly the whole way up belongs to the head: nobody looks at people from under their brows. Left to the eyes alone, white showed below them and he seemed to faint.
        const up = this.late[1], yaw = share(this.late[0], 10, 17), pitch = up > 0 ? Math.min(13, up * 0.85) : share(up, 10, 13), w = 7.5;
        this.yawSpeed += (w * w * (yaw - this.headYaw) - 2 * w * this.yawSpeed) * dt;
        this.headYaw += this.yawSpeed * dt;
        this.pitchSpeed += (w * w * (pitch - this.headPitch) - 2 * w * this.pitchSpeed) * dt;
        this.headPitch += this.pitchSpeed * dt;
        // ---- Both eyes, seen from the head as it will be: they turn against every movement of it, and towards each other for what is near.
        this.q.copy(head).multiply(turned(this.headYaw, this.headPitch)).invert();
        this.driftX += -this.driftX * dt / 0.8 + 0.09 * Math.sqrt(dt) * bell(r);
        this.driftY += -this.driftY * dt / 0.8 + 0.09 * Math.sqrt(dt) * bell(r);
        this.dir.applyQuaternion(this.q);
        const wide = Math.atan2(this.dir.x, this.dir.z) * DEG + this.driftX, high = Math.atan2(this.dir.y, Math.hypot(this.dir.x, this.dir.z)) * DEG + this.driftY, y = clamp(wide, -ASIDE, ASIDE), p = clamp(high, -DOWN, 8);
        this.strain = Math.abs(wide) > ASIDE || high < -DOWN ? this.strain + dt : 0;
        const cross = Math.atan2(apart, far) * DEG;
        // ---- Blinking
        if (this.t > this.nextBlink && !this.jumping) this.blink();
        this.shut = 0;
        if (this.blinkAt >= 0) {
            this.shut = blinkPath(this.t - this.blinkAt);
            if (this.t - this.blinkAt > 0.55) this.blinkAt = -1;
        }
        // What one looks with is not the middle of the pupil: its axis stands a few degrees further out and lower (goz/bakis.ts KAPPA). And in a blink the eye dips a little.
        this.left.yaw = y - cross + OUT;
        this.right.yaw = y + cross - OUT;
        this.left.pitch = this.right.pitch = p - LOW - 3 * this.shut;
    }
}
const wrap = (a: number): number => Math.atan2(Math.sin(a), Math.cos(a));
/** The head's part of a look so many degrees aside: little while the eyes manage alone, more beyond that. */
function share(v: number, easy: number, most: number): number {
    const a = Math.abs(v);
    return Math.sign(v) * Math.min(most, 0.24 * Math.max(0, Math.min(a, easy) - 2) + 0.62 * Math.max(0, a - easy));
}
const a1 = new Vector3(), b1 = new Vector3(), out = new Quaternion(), tilt = new Quaternion(), UP = new Vector3(0, 1, 0), LEFT = new Vector3(1, 0, 0);
/** Degrees between two points, seen from the eyes. */
function angle(a: Vector3, b: Vector3, eyes: Vector3): number { a1.copy(a).sub(eyes); b1.copy(b).sub(eyes); return a1.angleTo(b1) * DEG; }
/** A turn to the left and up, degrees. The same object every time. */
export function turned(yaw: number, pitch: number): Quaternion { return out.setFromAxisAngle(UP, yaw / DEG).multiply(tilt.setFromAxisAngle(LEFT, -pitch / DEG)); }

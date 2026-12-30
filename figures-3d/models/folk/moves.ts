// Movement for the villagers. A bare skeleton carries every clip; the characters share its bone names.
// Rotations are radians about world-aligned bone axes: +X tips a bone's lower end back, +Y turns it left, +Z swings it to its left.
import { AnimationClip, Bone, Skeleton, Vector3 } from "three";
import * as s from "clay/modeling";
import { recordClip } from "clay/modeling";
import { Flesh } from "../lib/flesh";
import { J, skeleton } from "../lib/person";
import { smooth } from "../../src/world/noise";

const TAU = Math.PI * 2, D = Math.PI / 180;
const f = new Flesh();
skeleton(f);
const frame = new Skeleton(f.order);
const b = (n: string): Bone => f.bones.get(n)!;
/** Arms rest 32 degrees out; this brings them to the sides. */
const HANG = 30 * D;

function arm(k: "L" | "R", swing: number, out: number, twist: number, elbow: number, wrist = 0, across = 0): void {
    const q = k === "L" ? 1 : -1;
    b("arm" + k).rotation.set(-swing, twist * q, (out - HANG) * q);
    b("fore" + k).rotation.set(-elbow, across * q, 0);
    b("hand" + k).rotation.set(wrist, 0, 0);
}
function leg(k: "L" | "R", hip: number, knee: number, foot: number, out = 0): void {
    const q = k === "L" ? 1 : -1;
    b("thigh" + k).rotation.set(-hip, 0, out * q);
    b("shin" + k).rotation.set(knee, 0, 0);
    // `foot` is the sole's own pitch against the ground, toe up positive.
    b("foot" + k).rotation.set(hip - knee - foot, 0, -out * q);
}
function trunk(lean: number, turn: number, side: number): void {
    b("spine").rotation.set(lean * 0.5, turn * 0.5, side * 0.5);
    b("chest").rotation.set(lean * 0.5, turn * 0.5, side * 0.5);
}
function gaze(nod: number, turn: number, tilt = 0): void {
    b("neck").rotation.set(nod * 0.4, turn * 0.4, tilt * 0.4);
    b("head").rotation.set(nod * 0.6, turn * 0.6, tilt * 0.6);
}
const p = new Vector3();
/** Drops the hips so the lower sole just touches the ground. */
function settle(extra = 0): void {
    const hips = b("hips");
    hips.position.y = J.hips[1];
    f.root.updateMatrixWorld(true);
    let low = 9;
    for (const k of ["L", "R"]) {
        for (const q of [[0, -0.079, 0.15], [0, -0.079, -0.07]]) {
            p.set(q[0], q[1], q[2]);
            low = Math.min(low, b("foot" + k).localToWorld(p).y);
        }
    }
    hips.position.y = J.hips[1] - low + extra;
}
function zero(): void {
    for (const o of f.order) o.rotation.set(0, 0, 0);
    b("hips").position.set(0, J.hips[1], 0);
}
function bump(x: number, mid: number, wide: number): number {
    let d = x - mid;
    d -= Math.round(d / TAU) * TAU;
    return Math.exp(-(d * d) / (wide * wide));
}
function stride(k: "L" | "R", a: number, reach: number, lift: number): void {
    const ph = ((a % TAU) + TAU) % TAU;
    const hip = reach * Math.cos(ph) + 0.05 + 0.1 * bump(ph, 1.62 * Math.PI, 0.7);
    const knee = 0.06 + lift * bump(ph, 1.42 * Math.PI, 0.72) + 0.24 * bump(ph, 0.24 * Math.PI, 0.42);
    const foot = 0.3 * bump(ph, 0, 0.42) - 0.62 * bump(ph, 1.16 * Math.PI, 0.46) + 0.04;
    leg(k, hip, knee, foot);
}
function gait(a: number, reach: number, lift: number, sway: number): void {
    stride("L", a, reach, lift);
    stride("R", a + Math.PI, reach, lift);
    const hips = b("hips");
    hips.rotation.set(0.02, -0.1 * Math.cos(a), 0.035 * sway * Math.sin(a));
    hips.position.x = 0.018 * sway * Math.sin(a);
}

const clips: AnimationClip[] = [];
function clip(name: string, seconds: number, pose: (t: number, a: number) => void): void {
    clips.push(recordClip(name, frame, seconds, (t) => {
        zero();
        pose(t, (t / seconds) * TAU);
    }, { fps: 30 }));
    zero();
}

export default function bake(): s.ModelWithAnimations {
    clip("walk", 1.08, (_t, a) => {
        gait(a, 0.4, 1.02, 1);
        trunk(0.05, 0.13 * Math.cos(a), -0.02 * Math.sin(a));
        gaze(-0.02, -0.05 * Math.cos(a));
        arm("L", -0.42 * Math.cos(a), 0.05, 0, 0.26 + 0.14 * Math.max(0, -Math.cos(a)));
        arm("R", 0.42 * Math.cos(a), 0.05, 0, 0.26 + 0.14 * Math.max(0, Math.cos(a)));
        settle();
    });
    // One arm steadies a sack on the shoulder.
    clip("haul", 1.16, (_t, a) => {
        gait(a, 0.35, 0.92, 1.3);
        trunk(0.16, 0.06 * Math.cos(a), 0.07 - 0.03 * Math.sin(a));
        gaze(-0.08, -0.12, -0.12);
        arm("L", -0.34 * Math.cos(a), 0.12, 0, 0.35);
        arm("R", 1.25, 0.42, 0.2, 2.15, 0.2);
        settle();
    });
    // Both hands on a basket at the waist.
    clip("carry", 1.1, (_t, a) => {
        gait(a, 0.36, 0.94, 1.1);
        trunk(-0.03, 0.04 * Math.cos(a), -0.02 * Math.sin(a));
        gaze(0.03, 0.06 * Math.sin(a * 0.5));
        arm("L", 0.42, 0.05, -0.35, 1.12, 0, -0.25);
        arm("R", 0.42, 0.05, -0.35, 1.12, 0, -0.25);
        settle();
    });
    // Hand up on a horse's halter or a crook.
    clip("lead", 1.1, (_t, a) => {
        gait(a, 0.38, 0.98, 1);
        trunk(0.05, 0.08 * Math.cos(a), 0);
        gaze(0, -0.08 + 0.05 * Math.sin(a));
        arm("L", -0.36 * Math.cos(a), 0.05, 0, 0.3);
        arm("R", 0.72 + 0.05 * Math.sin(a * 2), 0.18, 0, 0.95);
        settle();
    });
    clip("run", 0.6, (_t, a) => {
        const st = (k: "L" | "R", ph0: number): void => {
            const ph = ((ph0 % TAU) + TAU) % TAU;
            leg(k, 0.72 * Math.cos(ph) + 0.16, 0.2 + 1.55 * bump(ph, 1.4 * Math.PI, 0.85) + 0.3 * bump(ph, 0.3 * Math.PI, 0.5), -0.55 * bump(ph, 1.05 * Math.PI, 0.6) + 0.05);
        };
        st("L", a);
        st("R", a + Math.PI);
        b("hips").rotation.set(0.06, -0.16 * Math.cos(a), 0);
        trunk(0.2, 0.26 * Math.cos(a), 0);
        gaze(-0.16, -0.08 * Math.cos(a));
        arm("L", -0.95 * Math.cos(a) + 0.1, 0.22, 0, 1.35);
        arm("R", 0.95 * Math.cos(a) + 0.1, 0.22, 0, 1.35);
        settle(0.05 * (0.5 + 0.5 * Math.cos(a * 2 + 0.9)));
    });
    clip("idle", 6, (_t, a) => {
        const w = Math.sin(a), br = Math.sin(a * 2);
        leg("L", 0.03, 0.05 + 0.08 * Math.max(0, w), 0, 0.05);
        leg("R", 0.03, 0.05 + 0.08 * Math.max(0, -w), 0, 0.05);
        b("hips").position.x = -0.028 * w;
        b("hips").rotation.z = -0.03 * w;
        trunk(0.03 + 0.012 * br, 0.05 * w, 0.03 * w);
        gaze(0.02 + 0.04 * Math.sin(a * 2 + 1), 0.34 * Math.sin(a + 0.7) * Math.abs(Math.sin(a * 0.5)), 0.03 * w);
        arm("L", 0.06 + 0.02 * br, 0.04, 0, 0.22);
        arm("R", 0.04 + 0.02 * br, 0.04, 0, 0.26);
        settle();
    });
    clip("talk", 5, (_t, a) => {
        const w = Math.sin(a), g = Math.max(0, Math.sin(a * 2 + 0.4)), h = Math.max(0, Math.sin(a * 3 + 2));
        leg("L", 0.03, 0.06, 0, 0.06);
        leg("R", 0.03, 0.06, 0, 0.06);
        b("hips").position.x = -0.02 * w;
        trunk(0.04 + 0.03 * g, 0.12 * w, 0.02 * w);
        gaze(0.05 * Math.sin(a * 4), 0.1 * Math.sin(a * 2), 0.06 * w);
        arm("L", 0.3 + 0.45 * g, 0.12 + 0.12 * g, 0.2, 0.75 + 0.5 * g + 0.12 * Math.sin(a * 6), -0.2 * g, 0.2);
        arm("R", 0.22 + 0.5 * h, 0.1 + 0.16 * h, 0.2, 0.7 + 0.45 * h + 0.1 * Math.sin(a * 7), -0.2 * h, 0.2);
        settle();
    });
    // Seller behind a counter: hands on the board, then a welcoming sweep.
    clip("sell", 5.5, (_t, a) => {
        const g = Math.pow(Math.max(0, Math.sin(a)), 0.7), w = Math.sin(a * 2);
        leg("L", 0.05, 0.08, 0, 0.09);
        leg("R", 0.05, 0.08, 0, 0.09);
        trunk(0.12 - 0.06 * g, 0.16 * w, 0);
        gaze(-0.02, 0.3 * Math.sin(a + 1.2), 0.04 * w);
        arm("L", 0.62, 0.18, 0, 0.62, -0.4);
        arm("R", 0.62 + 0.35 * g, 0.18 + 0.55 * g, 0.3 * g, 0.62 + 0.25 * g, -0.4 + 0.1 * g);
        settle();
    });
    // Smith: lift, strike, small rebound. The blow lands at 0.62 of the clip.
    clip("hammer", 1.3, (t) => {
        const u = t / 1.3;
        const up = smooth(0.08, 0.46, u) * (1 - smooth(0.5, 0.62, u)), tap = 0.18 * bump((u - 0.72) * 14, 0, 1);
        const hit = bump((u - 0.63) * 26, 0, 1);
        leg("L", 0.26, 0.24, 0, 0.12);
        leg("R", -0.12, 0.14, 0, 0.12);
        b("hips").rotation.y = -0.22;
        trunk(0.34 - 0.2 * up + 0.07 * hit, 0.2 - 0.36 * up, -0.04 + 0.05 * up);
        gaze(0.3 + 0.1 * up, -0.05);
        arm("R", 0.62 + 1.5 * (up + tap), 0.2 + 0.18 * up, 0, 0.72 + 1.0 * up, -0.35 + 0.55 * up);
        arm("L", 0.78, 0.1, -0.35, 0.72, 0, -0.25);
        settle();
    });
    // Log splitting with a long axe. Lands at 0.55.
    clip("chop", 2.1, (t) => {
        const u = t / 2.1;
        const up = smooth(0.1, 0.4, u) * (1 - smooth(0.44, 0.55, u)), low = smooth(0.44, 0.56, u) * (1 - smooth(0.74, 0.98, u));
        leg("L", 0.12 + 0.34 * low, 0.16 + 0.5 * low, 0, 0.16);
        leg("R", 0.12 + 0.34 * low, 0.16 + 0.5 * low, 0, 0.16);
        trunk(0.2 - 0.34 * up + 0.52 * low, 0, 0);
        gaze(0.28 + 0.1 * up - 0.18 * low, 0);
        const raise = 0.55 + 2.25 * up + 0.12 * low;
        arm("R", raise, 0.0, -0.4, 0.85 + 0.62 * up - 0.6 * low, 0, -0.42);
        arm("L", raise - 0.08, 0.0, -0.4, 0.85 + 0.62 * up - 0.6 * low, 0, -0.42);
        settle();
    });
    // Turning the well handle; the hand goes round once per clip.
    clip("crank", 2, (_t, a) => {
        leg("L", 0.24, 0.2, 0, 0.1);
        leg("R", -0.14, 0.12, 0, 0.1);
        trunk(0.2 + 0.09 * Math.cos(a), 0.1 * Math.sin(a), 0);
        gaze(0.12, 0.1);
        arm("R", 1.02 + 0.3 * Math.cos(a), 0.05, 0, 0.72 - 0.34 * Math.sin(a), -0.2);
        arm("L", 0.92 + 0.3 * Math.cos(a), 0.0, -0.3, 0.82 - 0.34 * Math.sin(a), -0.2, -0.3);
        settle();
    });
    clip("sweep", 1.7, (_t, a) => {
        const w = Math.sin(a);
        leg("L", 0.16, 0.2, 0, 0.08);
        leg("R", -0.06, 0.12, 0, 0.08);
        b("hips").rotation.y = 0.12 * w;
        trunk(0.2, 0.3 * w, 0);
        gaze(0.3, -0.2 * w);
        arm("R", 0.78 + 0.1 * w, 0.0, -0.3, 1.3 + 0.12 * w, 0, -0.3);
        arm("L", 0.5 - 0.16 * w, 0.04, -0.35, 0.62 - 0.1 * w, 0, -0.32);
        settle();
    });
    // Hoeing: reach, bite, draw back.
    clip("hoe", 1.9, (t) => {
        const u = t / 1.9;
        const up = smooth(0.05, 0.36, u) * (1 - smooth(0.4, 0.52, u)), pull = smooth(0.52, 0.86, u) * (1 - smooth(0.9, 1, u));
        leg("L", 0.3, 0.32, 0, 0.1);
        leg("R", -0.18, 0.16, 0, 0.1);
        trunk(0.42 - 0.2 * up - 0.08 * pull, 0.06, 0);
        gaze(0.18, 0);
        arm("R", 0.86 + 0.62 * up - 0.36 * pull, 0.0, -0.3, 0.5 + 0.5 * pull + 0.2 * up, 0, -0.3);
        arm("L", 1.08 + 0.55 * up - 0.42 * pull, 0.0, -0.35, 0.28 + 0.6 * pull + 0.1 * up, 0, -0.3);
        settle();
    });
    clip("scythe", 2.4, (t) => {
        const u = t / 2.4;
        const w = u < 0.45 ? -Math.cos((u / 0.45) * Math.PI) : Math.cos(((u - 0.45) / 0.55) * Math.PI);
        leg("L", 0.22 + 0.05 * w, 0.26, 0, 0.16);
        leg("R", 0.02 - 0.05 * w, 0.2, 0, 0.16);
        b("hips").rotation.y = 0.24 * w;
        trunk(0.36, 0.62 * w, 0);
        gaze(0.2, -0.32 * w);
        arm("R", 0.86, 0.16, -0.1, 0.42, 0, -0.1);
        arm("L", 0.72, 0.2, -0.3, 0.72, 0, -0.35);
        settle();
    });
    // Seated on a bench (seat 0.46 high), mug in the right hand.
    clip("sit", 6, (t, a) => {
        const sip = smooth(0.42, 0.5, t / 6) * (1 - smooth(0.6, 0.7, t / 6)), w = Math.sin(a);
        leg("L", 1.5, 1.46, 0, 0.1);
        leg("R", 1.5, 1.5, 0, 0.1);
        trunk(0.06 - 0.12 * sip, 0.1 * w, 0.02 * w);
        gaze(0.04 - 0.24 * sip, 0.3 * Math.sin(a * 2 + 0.5) * (1 - sip));
        arm("L", 0.5, 0.06, -0.1, 0.9, 0, -0.1);
        arm("R", 0.5 + 0.62 * sip, 0.08, -0.12, 0.95 + 1.02 * sip, -0.1, -0.2);
        b("hips").position.y = 0.585;
    });
    // Angler sitting on the jetty's edge, legs over the water.
    clip("fish", 5, (_t, a) => {
        const w = Math.sin(a), twitch = 0.06 * bump(a, 4.2, 0.18);
        leg("L", 1.42, 1.12 + 0.05 * w, 0.1, 0.08);
        leg("R", 1.42, 1.02 - 0.05 * w, 0.1, 0.08);
        trunk(0.14 + 0.02 * w, 0, 0);
        gaze(0.18, 0.12 * Math.sin(a + 1));
        arm("R", 0.62 + twitch, 0.06, -0.1, 0.92 + 0.02 * w + twitch, 0, -0.12);
        arm("L", 0.42, 0.08, -0.2, 1.1, 0, -0.3);
        b("hips").position.y = 0.12;
    });
    // Pumping the forge bellows.
    clip("pump", 1.8, (_t, a) => {
        const w = 0.5 - 0.5 * Math.cos(a);
        leg("L", 0.22 + 0.12 * w, 0.2 + 0.2 * w, 0, 0.1);
        leg("R", -0.1 + 0.1 * w, 0.14 + 0.16 * w, 0, 0.1);
        trunk(0.12 + 0.3 * w, 0, 0);
        gaze(0.05, 0.35);
        arm("R", 1.9 - 0.85 * w, 0.02, -0.1, 0.5 + 0.3 * w);
        arm("L", 1.82 - 0.85 * w, 0.02, -0.25, 0.55 + 0.3 * w, 0, -0.2);
        settle();
    });
    // Kneeling at the water's edge, scrubbing linen on a stone.
    clip("wash", 1.5, (_t, a) => {
        const w = Math.sin(a);
        leg("L", 1.18, 2.35, -1.2, 0.08);
        leg("R", 1.18, 2.35, -1.2, 0.08);
        trunk(0.72 + 0.12 * w, 0.04 * w, 0);
        gaze(-0.15, 0);
        arm("R", 0.62 + 0.24 * w, 0.02, -0.12, 0.5 - 0.3 * w, 0, -0.1);
        arm("L", 0.62 - 0.05 * w, 0.02, -0.12, 0.5, 0, -0.1);
        b("hips").position.y = 0.46;
        b("hips").rotation.x = 0.16;
    });
    // Lute: left hand on the neck, right hand strumming.
    clip("play", 2.4, (_t, a) => {
        const w = Math.sin(a), st = Math.sin(a * 6);
        leg("L", 0.05, 0.08 + 0.06 * Math.max(0, w), 0, 0.09);
        leg("R", 0.05, 0.08 + 0.1 * Math.max(0, Math.sin(a * 4)), 0, 0.09);
        b("hips").position.x = -0.02 * w;
        trunk(0.02, 0.12 * w, 0.04 * w);
        gaze(0.02 + 0.06 * Math.sin(a * 4), 0.18 * w + 0.12, 0.08 * w);
        arm("L", 0.7, 0.42, -0.1, 1.5 + 0.06 * Math.sin(a * 3), 0, 0.1);
        arm("R", 0.42, 0.1, -0.5, 1.25 + 0.07 * st, 0.1, -0.55);
        settle();
    });
    // Hauling on the bell rope.
    clip("toll", 2.6, (_t, a) => {
        const w = 0.5 - 0.5 * Math.cos(a);
        leg("L", 0.1 + 0.3 * w, 0.14 + 0.5 * w, 0, 0.1);
        leg("R", 0.02 + 0.3 * w, 0.12 + 0.5 * w, 0, 0.1);
        trunk(0.02 + 0.3 * w, 0, 0);
        gaze(-0.35 + 0.4 * w, 0);
        arm("R", 2.75 - 1.7 * w, 0.0, -0.2, 0.3 + 0.75 * w, 0, -0.2);
        arm("L", 2.6 - 1.7 * w, 0.0, -0.2, 0.35 + 0.75 * w, 0, -0.2);
        settle();
    });
    return { root: f.root, animations: clips };
}

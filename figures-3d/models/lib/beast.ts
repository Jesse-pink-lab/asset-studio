// Four-legged animals from proportions: one blended body, a small rig, and walk, graze and idle clips.
import { AnimationClip, Bone, Skeleton, Vector3 } from "three";
import * as s from "clay/modeling";
import { recordClip } from "clay/modeling";
import { clamp, noise2, smooth } from "../../src/world/noise";
import { Tint } from "./kit";
import { blend, capsule, egg, Flesh, Weight } from "./flesh";

export type Beast = {
    name: string; long: number; tall: number; chest: number; belly: number; rump: number; leg: number; neck: number; neckUp: number; neckR: number; head: number; headR: number; muzzle: number;
    ear: number; earDrop: number; tail: number; tailR: number; coat: (x: number, y: number, z: number, part: string) => Tint; wool: number; mane: number; horns: number; hump: number; step: number; stride: number; pace: number; udder?: boolean;
};
const TAU = Math.PI * 2;
function bump(x: number, mid: number, wide: number): number {
    let d = x - mid;
    d -= Math.round(d / TAU) * TAU;
    return Math.exp(-(d * d) / (wide * wide));
}

export function beast(q: Beast): s.ModelWithAnimations {
    const f = new Flesh();
    const H = q.tall, L = q.long, half = L / 2;
    const top = H * 0.8, knee = H * 0.4, hock = H * 0.43, wide = Math.min(q.chest, q.rump) * 0.52;
    const nx = Math.cos(q.neckUp), ny = Math.sin(q.neckUp);
    const n0 = [0, H * 0.86, half * 0.92], n1 = [0, n0[1] + ny * q.neck, n0[2] + nx * q.neck];
    const h1 = [0, n1[1] - q.head * 0.42, n1[2] + q.head * 0.86];
    f.bone("body", undefined, 0, top, 0);
    f.bone("neck", "body", n0[0], n0[1], n0[2]);
    f.bone("head", "neck", n1[0], n1[1], n1[2]);
    f.bone("tail", "body", 0, H * 0.93, -half - q.rump * 0.62);
    const legs = ["FL", "FR", "BL", "BR"];
    for (const l of legs) {
        const x = l[1] === "L" ? wide : -wide, front = l[0] === "F", z = front ? half * 0.86 : -half * 0.92;
        f.bone("up" + l, "body", x, top * 0.9, z);
        f.bone("low" + l, "up" + l, x, front ? knee : hock, z + (front ? 0.01 : -0.05) * H);
        f.bone("hoof" + l, "low" + l, x, H * 0.09, z + (front ? 0.012 : -0.012) * H);
    }
    const limb = (x: number, y: number, z: number): number => {
        let d = 9;
        const m = Math.abs(x);
        const a = z > 0;
        const lz = a ? half * 0.86 : -half * 0.92, r = q.leg;
        const kz = lz + (a ? 0.01 : -0.05) * H, hz = lz + (a ? 0.012 : -0.012) * H, ky = a ? knee : hock;
        d = Math.min(d, capsule(m, y, z, wide * 0.9, top * 0.82, lz, wide, ky, kz, r * (a ? 1.75 : 2.1), r * 1.02));
        d = blend(d, capsule(m, y, z, wide, ky, kz, wide, H * 0.09, hz, r * 0.98, r * 0.72), r * 0.6);
        d = blend(d, capsule(m, y, z, wide, H * 0.075, hz, wide, H * 0.022, hz + H * 0.02, r * 0.86, r * 1.12), r * 0.4);
        return Math.max(d, -y + 0.002);
    };
    const field = (x: number, y: number, z: number): number => {
        const by = H * 0.7;
        let d = egg(x, y, z, 0, by + H * 0.02, half * 0.56, q.chest, q.chest * 1.16, half * 0.66);
        d = blend(d, egg(x, y, z, 0, by - H * 0.015, 0, q.belly, q.belly * 1.04, half * 0.9), H * 0.16);
        d = blend(d, egg(x, y, z, 0, by + H * 0.045, -half * 0.68, q.rump, q.rump * 1.1, half * 0.52), H * 0.14);
        if (q.hump > 0) d = blend(d, egg(x, y, z, 0, by + q.chest * 0.95, half * 0.62, q.chest * 0.4, q.hump, half * 0.34), H * 0.1);
        d = blend(d, capsule(x, y, z, 0, n0[1] - H * 0.08, n0[2] - half * 0.12, n1[0], n1[1], n1[2], q.neckR * 1.32, q.neckR * 0.86), H * 0.09);
        if (q.wool > 0) d += q.wool * (0.55 * noise2(x * 17 + 3, z * 17 + y * 13) + 0.45 * Math.abs(noise2(y * 24 + x * 7, z * 25)) - 0.35);
        d = blend(d, limb(x, y, z), H * 0.055);
        if (q.udder === true) d = blend(d, egg(x, y, z, 0, by - q.belly * 0.98, -half * 0.52, q.belly * 0.42, q.belly * 0.3, half * 0.2), H * 0.05);
        // Skull and muzzle.
        const mz = [h1[1], h1[2]];
        d = blend(d, egg(x, y, z, 0, n1[1] + q.headR * 0.12, n1[2] + q.head * 0.16, q.headR * 0.94, q.headR * 1.1, q.head * 0.36), H * 0.05);
        d = blend(d, capsule(x, y, z, 0, n1[1] - q.head * 0.03, n1[2] + q.head * 0.26, 0, mz[0], mz[1], q.headR * 0.84, q.muzzle), H * 0.045);
        d = blend(d, egg(x, y, z, 0, mz[0], mz[1] + q.muzzle * 0.25, q.muzzle * 1.08, q.muzzle * 0.95, q.muzzle * 0.85), H * 0.02);
        return d;
    };
    const weigh = (x: number, y: number, z: number): Weight[] => {
        const front = z > 0, k = (front ? "F" : "B") + (x > 0 ? "L" : "R");
        const lz = front ? half * 0.86 : -half * 0.92;
        // Along the neck and head.
        const t = ((y - n0[1]) * ny + (z - n0[2]) * nx) / q.neck;
        const inNeck = smooth(-0.3, 0.35, t) * smooth(H * 0.5, H * 0.66, y + (z - n0[2]) * 0.9);
        const hd = smooth(0.72, 1.12, t + Math.max(0, z - n1[2]) * 1.4);
        const near = smooth(H * 0.23, H * 0.11, Math.hypot((Math.abs(x) - wide) * 0.8, z - lz)) * smooth(top * 0.98, top * 0.62, y) * (1 - inNeck);
        const ky = front ? knee : hock, low = smooth(ky + H * 0.055, ky - H * 0.055, y), hoof = smooth(H * 0.125, H * 0.065, y);
        const body = (1 - near) * (1 - inNeck);
        return [{ bone: "body", w: body }, { bone: "neck", w: inNeck * (1 - hd) }, { bone: "head", w: inNeck * hd }, { bone: "up" + k, w: near * (1 - low) }, { bone: "low" + k, w: near * low * (1 - hoof) }, { bone: "hoof" + k, w: near * low * hoof }];
    };
    const m = Math.max(q.chest, q.belly, q.rump) * 1.3 + q.wool * 2;
    const hx = Math.max(m, wide + q.leg * 2.6);
    const base: Tint = { r: 0.5, g: 0.5, b: 0.5 };
    f.sculpt(field, new Vector3(-hx, -0.02, -half - q.rump * 1.25), new Vector3(hx, Math.max(H * 1.1, n1[1] + q.headR * 1.7) + q.hump, Math.max(h1[2] + q.muzzle * 1.8, half + q.chest)), q.step, base, weigh, (x, y, z) => {
        const t = ((y - n0[1]) * ny + (z - n0[2]) * nx) / q.neck;
        const part = y < H * 0.055 ? "hoof" : z > n1[2] + q.head * 0.62 && y < n1[1] ? "muzzle" : t > 0.86 && z > n1[2] - q.headR ? "head" : y < H * 0.45 && Math.abs(Math.abs(x) - wide) < q.leg * 2.2 ? "leg" : "body";
        return q.coat(x, y, z, part);
    });
    const onHead = (): Weight[] => [{ bone: "head", w: 1 }];
    // Ears, eyes, horns.
    for (const e of [1, -1]) {
        const ex = q.headR * 0.72 * e, ey = n1[1] + q.headR * 0.72, ez = n1[2] + q.head * 0.03;
        const tx = ex + e * q.ear * 0.82, ty = ey + q.ear * (0.55 - q.earDrop), tz = ez - q.ear * 0.12;
        const g = q.step * 0.75;
        f.sculpt((x, y, z) => {
            const c = capsule(x, y, z, ex, ey, ez, tx, ty, tz, q.ear * 0.3, q.ear * 0.08);
            return Math.max(c, Math.abs(z - ez + (x - ex) * 0.12 * e) - q.ear * 0.085);
        }, new Vector3(Math.min(ex, tx) - q.ear * 0.42, Math.min(ey, ty) - q.ear * 0.42, ez - q.ear * 0.4), new Vector3(Math.max(ex, tx) + q.ear * 0.42, Math.max(ey, ty) + q.ear * 0.42, ez + q.ear * 0.4), g, base, onHead, (x, y, z) => q.coat(x, y, z, "ear"));
        const px = q.headR * 0.8 * e, py = n1[1] + q.headR * 0.22, pz = n1[2] + q.head * 0.36, er = q.headR * 0.15;
        f.sculpt((x, y, z) => egg(x, y, z, px, py, pz, er, er, er), new Vector3(px - er * 1.6, py - er * 1.6, pz - er * 1.6), new Vector3(px + er * 1.6, py + er * 1.6, pz + er * 1.6), er * 0.4, { r: 0.008, g: 0.006, b: 0.005 }, onHead);
        if (q.horns > 0) {
            const a = [ex * 0.8, ey + q.headR * 0.1, ez - q.headR * 0.1], b = [a[0] + e * q.horns * 0.62, a[1] + q.horns * 0.12, a[2] + q.horns * 0.08], c = [b[0] + e * q.horns * 0.1, b[1] + q.horns * 0.52, b[2] + q.horns * 0.16], r = q.headR * 0.17;
            f.sculpt((x, y, z) => blend(capsule(x, y, z, a[0], a[1], a[2], b[0], b[1], b[2], r, r * 0.72), capsule(x, y, z, b[0], b[1], b[2], c[0], c[1], c[2], r * 0.72, r * 0.22), r * 0.6),
                new Vector3(Math.min(a[0], c[0]) - r * 2, a[1] - r * 2, a[2] - r * 3), new Vector3(Math.max(a[0], c[0]) + r * 2, c[1] + r * 2, c[2] + r * 3), r * 0.55, base, onHead, (_x, y) => { const k = smooth(b[1], c[1], y); return { r: 0.5 - 0.36 * k, g: 0.43 - 0.33 * k, b: 0.32 - 0.26 * k }; });
        }
    }
    if (q.mane > 0) {
        // Hanging hair along the crest and a forelock.
        const strands = 30;
        for (let i = 0; i < strands; i++) {
            const u = i / (strands - 1), cy = n0[1] + (n1[1] - n0[1]) * u + q.neckR * (1.18 - 0.28 * u), cz = n0[2] + (n1[2] - n0[2]) * u - q.neckR * 0.62 * ny;
            const drop = q.mane * (0.8 + 0.35 * noise2(i * 1.7, 2)), sd = i % 3 === 0 ? -1 : 1;
            f.tube([{ x: 0, y: cy, z: cz, a: 0.012, b: 0.024 }, { x: sd * q.neckR * 0.72, y: cy - drop * 0.35, z: cz + 0.01, a: 0.013, b: 0.026 }, { x: sd * q.neckR * 1.02, y: cy - drop, z: cz + 0.02, a: 0.004, b: 0.008 }], 5, 5, 0, q.coat(0, cy, cz, "mane"), () => [{ bone: "neck", w: 1 - smooth(0.7, 1, u) }, { bone: "head", w: smooth(0.7, 1, u) }]);
        }
    }
    const ty = H * 0.93, tz = -half - q.rump * 0.62;
    const tuft = q.mane > 0 ? 2.6 : q.horns > 0 ? 1.9 : 1;
    f.tube([{ x: 0, y: ty + 0.01, z: tz + q.tailR * 2, a: q.tailR, b: q.tailR }, { x: 0, y: ty - q.tail * 0.12, z: tz - q.tail * 0.14, a: q.tailR * 0.95, b: q.tailR * 0.95 }, { x: 0, y: ty - q.tail * 0.6, z: tz - q.tail * 0.2, a: q.tailR * (q.mane > 0 ? 1.9 : 0.6), b: q.tailR * (q.mane > 0 ? 1.9 : 0.6), fold: 0.08 },
        { x: 0, y: ty - q.tail * 0.86, z: tz - q.tail * 0.18, a: q.tailR * tuft * 0.8, b: q.tailR * tuft * 0.8, fold: 0.14 }, { x: 0, y: ty - q.tail, z: tz - q.tail * 0.16, a: q.tailR * 0.12, b: q.tailR * 0.12 }], 9, 14, 3, q.coat(0, ty, tz, q.mane > 0 ? "mane" : "tail"), () => [{ bone: "tail", w: 1 }]);
    const root = f.finish(q.name, H * 0.32);

    // ---- Movement ----
    const frame = new Skeleton(f.order);
    const b = (n: string): Bone => f.bones.get(n)!;
    const p = new Vector3();
    const settle = (): void => {
        b("body").position.y = top;
        f.root.updateMatrixWorld(true);
        let low = 9;
        for (const l of legs) low = Math.min(low, b("hoof" + l).localToWorld(p.set(0, -H * 0.09, H * 0.02)).y);
        b("body").position.y = top - low;
    };
    const zero = (): void => {
        for (const o of f.order) o.rotation.set(0, 0, 0);
        b("body").position.set(0, top, 0);
    };
    const clips: AnimationClip[] = [];
    const clip = (name: string, seconds: number, pose: (t: number, a: number) => void): void => {
        clips.push(recordClip(name, frame, seconds, (t) => {
            zero();
            pose(t, (t / seconds) * TAU);
        }, { fps: 24 }));
        zero();
    };
    const step = (l: string, a: number, reach: number, lift: number): void => {
        const ph = ((a % TAU) + TAU) % TAU, front = l[0] === "F";
        const sw = bump(ph, 1.45 * Math.PI, 0.78);
        const hip = -reach * Math.cos(ph) - (front ? 0.05 : -0.04) - 0.16 * sw;
        const k = lift * sw * (front ? 1 : -0.72) + 0.02;
        b("up" + l).rotation.x = hip - (front ? 0 : -0.24 * sw);
        b("low" + l).rotation.x = k;
        b("hoof" + l).rotation.x = -(hip + k) * 0.8 + 0.5 * sw * (front ? 1 : 0.7);
    };
    const reach = q.stride;
    clip("walk", q.pace, (_t, a) => {
        step("BL", a, reach, 0.9);
        step("FL", a - TAU * 0.25, reach, 0.95);
        step("BR", a - Math.PI, reach, 0.9);
        step("FR", a - TAU * 0.75, reach, 0.95);
        b("body").rotation.set(0.012 * Math.sin(a * 2), 0.02 * Math.sin(a), 0.022 * Math.sin(a));
        b("neck").rotation.set(0.05 + 0.055 * Math.sin(a * 2 + 0.6), 0.03 * Math.sin(a), 0);
        b("head").rotation.set(-0.03 * Math.sin(a * 2 + 0.6), 0, 0);
        b("tail").rotation.set(0.08, 0, 0.16 * Math.sin(a));
        settle();
    });
    // Neck angle that brings the muzzle to the grass.
    const down = clamp(Math.asin(clamp((n0[1] - q.muzzle) / (q.neck + q.head * 0.62), 0, 1)) + q.neckUp, 0, 2.1);
    clip("graze", 8, (_t, a) => {
        const chew = Math.sin(a * 12), pull = Math.max(0, Math.sin(a * 4)) ** 4;
        const lift = smooth(0.82, 0.95, Math.sin(a * 0.5 + 0.2) ** 8) * 0.0;
        step("BL", 0.2, 0.05, 0);
        step("FL", 2.6, 0.12, 0);
        step("BR", 2.8, 0.05, 0);
        step("FR", 0.3, 0.12, 0);
        b("neck").rotation.set(down * 0.9 - 0.05 * pull - lift, 0.13 * Math.sin(a), 0);
        b("head").rotation.set(-down * 0.3 + 0.2 + 0.03 * chew + 0.07 * pull, 0.08 * Math.sin(a + 1), 0.05 * Math.sin(a * 2));
        b("tail").rotation.set(0.04, 0, 0.42 * Math.sin(a * 5) * smooth(0.2, 0.9, Math.sin(a * 0.5 + 2) ** 2));
        settle();
    });
    clip("idle", 7, (_t, a) => {
        step("BL", 0.1, 0.03, 0);
        step("FL", 3.0, 0.03, 0);
        step("BR", 2.9, 0.03, 0);
        step("FR", 0.2, 0.03, 0);
        b("neck").rotation.set(0.05 + 0.05 * Math.sin(a), 0.4 * Math.sin(a) * Math.abs(Math.sin(a * 0.5 + 0.6)), 0);
        b("head").rotation.set(0.04 * Math.sin(a * 2), 0.24 * Math.sin(a - 0.3), 0.05 * Math.sin(a * 2));
        b("tail").rotation.set(0.05, 0, 0.36 * Math.sin(a * 6) * smooth(0.3, 1, Math.sin(a * 0.5) ** 2));
        settle();
    });
    // A bounding trot for the dog, a jog for the rest.
    clip("trot", q.pace * 0.55, (_t, a) => {
        step("BL", a, reach * 1.35, 1.3);
        step("FR", a - 0.2, reach * 1.35, 1.35);
        step("BR", a - Math.PI, reach * 1.35, 1.3);
        step("FL", a - Math.PI - 0.2, reach * 1.35, 1.35);
        b("neck").rotation.set(0.04 * Math.sin(a * 2), 0, 0);
        b("tail").rotation.set(0.5, 0, 0.35 * Math.sin(a * 2));
        settle();
        b("body").position.y += H * 0.03 * (0.5 + 0.5 * Math.cos(a * 2));
    });
    return { root, animations: clips };
}

// Hens, ducks and geese: body, neck, head, wings folded, two legs, and clips for the yard and the water.
import { AnimationClip, Bone, Skeleton, Vector3 } from "three";
import * as s from "clay/modeling";
import { recordClip } from "clay/modeling";
import { noise2, smooth } from "../../src/world/noise";
import { Tint } from "./kit";
import { blend, capsule, egg, Flesh, Weight } from "./flesh";

export type Fowl = { name: string; size: number; neck: number; neckR: number; tail: number; comb: boolean; bill: "peck" | "flat"; legs: boolean; paint: (x: number, y: number, z: number, part: string) => Tint };
const TAU = Math.PI * 2;

export function fowl(q: Fowl): s.ModelWithAnimations {
    const f = new Flesh(), k = q.size, by = q.legs ? 0.62 * k : 0.2 * k;
    const n0 = [0, by + 0.16 * k, 0.3 * k], n1 = [0, by + 0.16 * k + q.neck * k, 0.42 * k];
    f.bone("body", undefined, 0, by, 0);
    f.bone("neck", "body", n0[0], n0[1], n0[2]);
    f.bone("head", "neck", n1[0], n1[1], n1[2]);
    if (q.legs) for (const e of [1, -1]) f.bone(e > 0 ? "legL" : "legR", "body", e * 0.13 * k, by - 0.1 * k, 0.02 * k);
    const weigh = (_x: number, y: number, z: number): Weight[] => {
        const n = smooth(n0[1] - 0.06 * k, n0[1] + 0.12 * k, y) * smooth(0.06 * k, 0.26 * k, z), h = smooth(n1[1] - 0.09 * k, n1[1] + 0.02 * k, y) * n;
        return [{ bone: "body", w: 1 - n }, { bone: "neck", w: n - h }, { bone: "head", w: h }];
    };
    const g = 0.021 * k / 0.5 * (k < 0.4 ? 0.7 : 0.62);
    f.sculpt((x, y, z) => {
        const ruf = 0.012 * k * noise2(x * 30 / k * 0.5, z * 24 / k * 0.5 + y * 20);
        let d = egg(x, y, z, 0, by, 0, 0.25 * k, 0.25 * k, 0.42 * k) + ruf;
        d = blend(d, egg(x, y, z, 0, by + 0.02 * k, 0.22 * k, 0.2 * k, 0.21 * k, 0.2 * k), 0.12 * k);
        d = blend(d, capsule(x, y, z, 0, by + 0.09 * k, -0.28 * k, 0, by + (0.12 + q.tail) * k, (-0.5 - q.tail * 0.35) * k, 0.12 * k, 0.035 * k) + ruf, 0.12 * k);
        d = blend(d, egg(Math.abs(x), y, z, 0.215 * k, by + 0.045 * k, -0.06 * k, 0.055 * k, 0.15 * k, 0.31 * k) + ruf * 0.6, 0.02 * k);
        d = blend(d, capsule(x, y, z, 0, n0[1] - 0.05 * k, n0[2] - 0.05 * k, n1[0], n1[1], n1[2], q.neckR * 1.5 * k, q.neckR * k), 0.1 * k);
        return blend(d, egg(x, y, z, 0, n1[1] + 0.035 * k, n1[2] + 0.03 * k, 0.082 * k, 0.085 * k, 0.105 * k), 0.05 * k);
    }, new Vector3(-0.32 * k, by - 0.3 * k, (-0.62 - q.tail * 0.5) * k), new Vector3(0.32 * k, n1[1] + 0.18 * k, 0.62 * k), g, { r: 1, g: 1, b: 1 }, weigh, (x, y, z) => {
        const part = y > n1[1] - 0.06 * k ? "head" : y > n0[1] + 0.06 * k && z > 0.12 * k ? "neck" : z < -0.4 * k ? "tail" : Math.abs(x) > 0.2 * k ? "wing" : "body";
        return q.paint(x / k, (y - by) / k, z / k, part);
    });
    const onHead = (): Weight[] => [{ bone: "head", w: 1 }];
    const hx = n1[1] + 0.03 * k, hz = n1[2] + 0.1 * k;
    f.sculpt((x, y, z) => (q.bill === "peck" ? capsule(x, y, z, 0, hx, hz, 0, hx - 0.02 * k, hz + 0.09 * k, 0.03 * k, 0.006 * k) : egg(x, y, z, 0, hx - 0.012 * k, hz + 0.06 * k, 0.04 * k, 0.018 * k, 0.085 * k)), new Vector3(-0.06 * k, hx - 0.06 * k, hz - 0.05 * k), new Vector3(0.06 * k, hx + 0.05 * k, hz + 0.17 * k), 0.011 * k, { r: 0.72, g: 0.32, b: 0.045 }, onHead);
    for (const e of [1, -1]) f.sculpt((x, y, z) => egg(x, y, z, e * 0.07 * k, hx + 0.024 * k, n1[2] + 0.07 * k, 0.014 * k, 0.014 * k, 0.014 * k), new Vector3(e * 0.07 * k - 0.024 * k, hx, n1[2] + 0.045 * k), new Vector3(e * 0.07 * k + 0.024 * k, hx + 0.05 * k, n1[2] + 0.095 * k), 0.006 * k, { r: 0.01, g: 0.008, b: 0.006 }, onHead);
    if (q.comb) {
        f.sculpt((x, y, z) => {
            let d = 9;
            for (let i = 0; i < 4; i++) d = blend(d, egg(x, y, z, 0, hx + (0.085 + 0.02 * Math.sin(i * 1.05 + 0.4)) * k, n1[2] + (0.085 - i * 0.04) * k, 0.013 * k, 0.038 * k, 0.026 * k), 0.012 * k);
            return blend(d, egg(x, y, z, 0, hx - 0.065 * k, hz + 0.01 * k, 0.016 * k, 0.036 * k, 0.018 * k), 0.004 * k);
        }, new Vector3(-0.03 * k, hx - 0.12 * k, n1[2] - 0.08 * k), new Vector3(0.03 * k, hx + 0.16 * k, hz + 0.05 * k), 0.0095 * k, { r: 0.5, g: 0.028, b: 0.02 }, onHead);
    }
    if (q.legs) for (const e of [1, -1]) {
        const x0 = e * 0.13 * k, w = (): Weight[] => [{ bone: e > 0 ? "legL" : "legR", w: 1 }];
        const leg: Tint = { r: 0.62, g: 0.3, b: 0.06 };
        f.tube([{ x: x0, y: by - 0.12 * k, z: 0.01 * k, a: 0.06 * k, b: 0.07 * k }, { x: x0, y: by - 0.28 * k, z: 0, a: 0.026 * k, b: 0.026 * k }, { x: x0, y: 0.03 * k, z: 0.02 * k, a: 0.018 * k, b: 0.018 * k }], 7, 7, 0, leg, w);
        for (const a of [-0.55, 0, 0.55]) f.tube([{ x: x0, y: 0.022 * k, z: 0.02 * k, a: 0.017 * k, b: 0.014 * k }, { x: x0 + Math.sin(a) * 0.13 * k, y: 0.008 * k, z: (0.02 + Math.cos(a) * 0.13) * k, a: 0.012 * k, b: 0.01 * k }], 5, 2, 0, leg, w);
    }
    const root = f.finish(q.name, 0.18 * k, q.legs);
    const frame = new Skeleton(f.order), b = (n: string): Bone => f.bones.get(n)!;
    const clips: AnimationClip[] = [];
    const clip = (name: string, sec: number, pose: (a: number) => void): void => {
        const zero = (): void => {
            for (const o of f.order) o.rotation.set(0, 0, 0);
            b("body").position.set(0, by, 0);
        };
        clips.push(recordClip(name, frame, sec, (t) => {
            zero();
            pose((t / sec) * TAU);
        }, { fps: 24 }));
        zero();
    };
    if (q.legs) {
        clip("walk", 0.62, (a) => {
            b("legL").rotation.x = 0.62 * Math.cos(a);
            b("legR").rotation.x = -0.62 * Math.cos(a);
            b("body").position.y = by - 0.018 * k * Math.abs(Math.cos(a)) * 2;
            b("body").rotation.z = 0.06 * Math.sin(a);
            // The head holds still while the body catches up, then darts forward.
            const dart = Math.sin(a * 2);
            b("neck").rotation.x = 0.2 * dart;
            b("head").rotation.x = -0.2 * dart;
        });
        clip("peck", 2.6, (a) => {
            const d = Math.pow(Math.max(0, Math.sin(a * 1.0)), 0.6) * (0.72 + 0.28 * Math.max(0, Math.sin(a * 7)));
            b("body").rotation.x = 0.52 * d;
            b("neck").rotation.x = 1.25 * d;
            b("head").rotation.x = 0.2 * d;
            b("legL").rotation.x = -0.52 * d;
            b("legR").rotation.x = -0.52 * d;
        });
        clip("idle", 4, (a) => {
            const j = Math.sign(Math.sin(a * 2)) * Math.min(1, Math.abs(Math.sin(a * 2)) * 6);
            b("neck").rotation.y = 0.5 * j;
            b("head").rotation.set(0.08 * Math.sin(a * 3), 0.35 * j, 0.1 * j);
        });
    } else {
        clip("swim", 3.2, (a) => {
            b("body").rotation.set(0.025 * Math.sin(a * 2), 0.03 * Math.sin(a), 0.035 * Math.sin(a + 1));
            b("body").position.y = by + 0.012 * k * Math.sin(a * 2);
            b("neck").rotation.set(0.06 * Math.sin(a * 2), 0.22 * Math.sin(a), 0);
            b("head").rotation.y = 0.24 * Math.sin(a - 0.4);
        });
        clip("dabble", 3.6, (a) => {
            const d = smooth(0.1, 0.6, Math.sin(a));
            b("body").rotation.x = 0.32 * d;
            b("neck").rotation.x = 1.5 * d + 0.08 * Math.sin(a * 9) * d;
            b("head").rotation.x = 0.3 * d;
        });
    }
    return { root, animations: clips };
}

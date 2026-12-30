// A villager from a short description: build, clothes, hair and hat.
import { Group, Vector3 } from "three";
import { clamp, noise2, smooth } from "../../src/world/noise";
import { hex, Tint } from "./kit";
import { blend, capsule, carve, egg, Flesh, Ring, Weigh, Weight } from "./flesh";

export type Person = {
    name: string; height: number; girth: number; skin: Tint; hair: Tint; coat: Tint; under: Tint; legs: Tint; boots: Tint; belt: Tint;
    skirt: "tunic" | "gown" | "robe"; sleeve: "long" | "rolled"; hat: "none" | "straw" | "hood" | "coif" | "felt" | "cowl"; hatTint: Tint;
    beard: number; long: boolean; apron?: Tint; shawl?: Tint; child?: boolean; seed: number;
};

/** Joint places for a figure 1.72 m tall. Arms rest 32 degrees out from the body. */
export const J = {
    hips: [0, 0.903, 0], spine: [0, 1.0, 0.011], chest: [0, 1.112, -0.003], neck: [0, 1.403, -0.018], head: [0, 1.538, 0.017],
    arm: [0.18, 1.377, -0.026], elbow: [0.316, 1.158, -0.026], wrist: [0.45, 0.944, -0.026], tip: [0.55, 0.785, -0.02],
    thigh: [0.0965, 0.878, 0.011], knee: [0.1085, 0.468, 0.011], ankle: [0.1125, 0.079, -0.02], toe: [0.12, 0.02, 0.12],
};

export function skeleton(f: Flesh): void {
    const at = (n: string, p: string | undefined, j: number[], s = 1): void => { f.bone(n, p, j[0] * s, j[1], j[2]); };
    at("hips", undefined, J.hips);
    at("spine", "hips", J.spine);
    at("chest", "spine", J.chest);
    at("neck", "chest", J.neck);
    at("head", "neck", J.head);
    for (const s of [1, -1]) {
        const k = s > 0 ? "L" : "R";
        at("arm" + k, "chest", J.arm, s);
        at("fore" + k, "arm" + k, J.elbow, s);
        at("hand" + k, "fore" + k, J.wrist, s);
        at("thigh" + k, "hips", J.thigh, s);
        at("shin" + k, "thigh" + k, J.knee, s);
        at("foot" + k, "shin" + k, J.ankle, s);
    }
}

const one = (bone: string): Weigh => () => [{ bone, w: 1 }];
function torso(y: number): Weight[] {
    const c = smooth(1.12, 1.3, y), h = smooth(1.1, 0.94, y);
    return [{ bone: "chest", w: c }, { bone: "hips", w: h }, { bone: "spine", w: Math.max(0, 1 - c - h) }];
}
/** Cloth below the belt follows both legs, most at the hem. */
function skirtWeight(x: number, y: number, z: number, hem: number, loose: number): Weight[] {
    if (y > 0.96) return torso(y);
    const d = clamp((0.96 - y) / (0.96 - hem), 0, 1);
    const side = smooth(-0.11, 0.11, x);
    const leg = smooth(0, 0.7, d) * (0.62 - 0.2 * loose) * (0.75 + 0.25 * smooth(0, 0.12, Math.abs(z)));
    const low = hem < 0.4 ? smooth(0.55, 0.2, y) * 0.55 : 0;
    return [
        { bone: "hips", w: 1 - leg }, { bone: "thighL", w: leg * side * (1 - low) }, { bone: "thighR", w: leg * (1 - side) * (1 - low) },
        { bone: "shinL", w: leg * side * low }, { bone: "shinR", w: leg * (1 - side) * low },
    ];
}
function armWeight(k: string, s: number): Weigh {
    return (x, y, z) => {
        const dx = J.wrist[0] - J.arm[0], dy = J.wrist[1] - J.arm[1];
        const t = ((x * s - J.arm[0]) * dx + (y - J.arm[1]) * dy) / (dx * dx + dy * dy);
        const c = smooth(0.13, -0.12, t) * 0.75, e = smooth(0.43, 0.62, t), h = smooth(0.95, 1.05, t);
        void z;
        return [{ bone: "chest", w: c }, { bone: "arm" + k, w: (1 - c) * (1 - e) }, { bone: "fore" + k, w: e * (1 - h) }, { bone: "hand" + k, w: h }];
    };
}
function legWeight(k: string): Weigh {
    return (_x, y) => {
        const n = smooth(0.58, 0.43, y), f = smooth(0.13, 0.07, y), h = smooth(0.84, 0.95, y) * 0.5;
        return [{ bone: "hips", w: h }, { bone: "thigh" + k, w: (1 - h) * (1 - n) }, { bone: "shin" + k, w: n * (1 - f) }, { bone: "foot" + k, w: f }];
    };
}

export function person(p: Person): Group {
    const f = new Flesh();
    skeleton(f);
    const g = p.girth, woman = p.skirt === "gown";
    const cloth = (dirt: number): ((x: number, y: number, z: number, t: Tint) => Tint) => (x, y, z, t) => {
        const n = 1 + 0.12 * noise2(x * 9 + p.seed, y * 7) + 0.07 * noise2(x * 27, y * 22 + z * 19);
        const mud = dirt * smooth(0.5, 0.05, y) * (0.6 + 0.4 * noise2(x * 11, z * 11 + p.seed));
        return { r: t.r * n * (1 - mud * 0.35) + 0.02 * mud, g: t.g * n * (1 - mud * 0.42) + 0.013 * mud, b: t.b * n * (1 - mud * 0.5) + 0.007 * mud };
    };

    // Legs and boots.
    for (const s of [1, -1]) {
        const k = s > 0 ? "L" : "R";
        if (p.skirt !== "robe") {
            f.tube([
                { x: 0.088 * s, y: 0.95, z: -0.004, a: 0.098 * g, b: 0.104 * g }, { x: 0.092 * s, y: 0.8, z: 0.004, a: 0.086 * g, b: 0.092 * g }, { x: 0.096 * s, y: 0.64, z: 0.01, a: 0.068 * g, b: 0.073 * g },
                { x: 0.098 * s, y: 0.505, z: 0.014, a: 0.057, b: 0.061, fold: 0.03 }, { x: 0.099 * s, y: 0.4, z: 0.0, a: 0.056, b: 0.062 }, { x: 0.1 * s, y: 0.22, z: -0.008, a: 0.047, b: 0.05 },
            ], 16, 16, 5, p.legs, legWeight(k), cloth(0.7), s);
        }
        f.tube([
            { x: 0.1 * s, y: 0.345, z: -0.004, a: 0.066, b: 0.07 }, { x: 0.1 * s, y: 0.31, z: -0.004, a: 0.068, b: 0.072, fold: 0.02 }, { x: 0.1 * s, y: 0.2, z: -0.012, a: 0.056, b: 0.06, fold: 0.045 },
            { x: 0.1 * s, y: 0.12, z: -0.012, a: 0.05, b: 0.056, fold: 0.03 }, { x: 0.1 * s, y: 0.075, z: -0.006, a: 0.05, b: 0.062 },
        ], 16, 12, 4, p.boots, legWeight(k), cloth(1), s * 2);
        const cx = 0.102 * s;
        f.sculpt((x, y, z) => {
            const heel = capsule(x, y, z, cx, 0.052, -0.035, cx, 0.05, 0.03, 0.05, 0.05);
            const toe = capsule(x, y, z, cx, 0.046, 0.03, cx + 0.006 * s, 0.034, 0.142, 0.048, 0.037);
            const up = capsule(x, y, z, cx, 0.1, -0.014, cx, 0.06, 0.02, 0.05, 0.045);
            return Math.max(blend(blend(heel, toe, 0.04), up, 0.05), -(y - 0.004));
        }, new Vector3(cx - 0.085, -0.01, -0.11), new Vector3(cx + 0.085, 0.17, 0.2), 0.018, p.boots, one("foot" + k), cloth(1));
        f.tube([{ x: cx, y: 0.018, z: 0.046, a: 0.05, b: 0.128 }, { x: cx, y: 0.0, z: 0.046, a: 0.052, b: 0.131 }], 16, 2, 0, { r: p.boots.r * 0.5, g: p.boots.g * 0.5, b: p.boots.b * 0.5 }, one("foot" + k));
    }

    // Body garment from collar to hem.
    const hem = p.skirt === "tunic" ? 0.61 : p.skirt === "gown" ? 0.075 : 0.05;
    const bust = woman ? 0.018 : 0;
    const wide = p.skirt === "tunic" ? 0.232 : p.skirt === "gown" ? 0.335 : 0.27;
    const rings: Ring[] = [
        { x: 0, y: 1.468, z: -0.012, a: 0.062, b: 0.062 }, { x: 0, y: 1.445, z: -0.012, a: 0.094, b: 0.078 }, { x: 0, y: 1.418, z: -0.012, a: 0.158, b: 0.092 }, { x: 0, y: 1.37, z: -0.008, a: 0.188 * (woman ? 0.94 : 1), b: 0.108 * g },
        { x: 0, y: 1.29, z: 0.0, a: 0.182 * (woman ? 0.92 : 1) * g, b: 0.122 * g + bust }, { x: 0, y: 1.19, z: 0.004, a: 0.164 * (woman ? 0.9 : 1) * g, b: 0.12 * g + bust * 0.5 },
        { x: 0, y: 1.07, z: 0.004, a: (woman ? 0.136 : 0.156) * g, b: (woman ? 0.108 : 0.122) * g, fold: 0.012 }, { x: 0, y: 1.02, z: 0.002, a: (woman ? 0.15 : 0.162) * g, b: 0.124 * g, fold: 0.03 },
        { x: 0, y: 0.93, z: 0, a: 0.186 * g, b: 0.148 * g, fold: 0.035 },
    ];
    const steps = p.skirt === "tunic" ? 3 : 6;
    for (let i = 1; i <= steps; i++) {
        const v = i / steps;
        rings.push({ x: 0, y: 0.93 + (hem - 0.93) * v, z: 0, a: 0.186 * g + (wide - 0.186) * Math.pow(v, 0.8), b: 0.148 * g + (wide * 0.92 - 0.148) * Math.pow(v, 0.8), fold: 0.035 + 0.06 * v });
    }
    f.tube(rings, 46, p.skirt === "tunic" ? 34 : 50, p.skirt === "tunic" ? 7 : 9, p.coat, (x, y, z) => {
        const sh = smooth(0.12, 0.19, Math.abs(x)) * smooth(1.3, 1.4, y) * 0.35;
        const base = skirtWeight(x, y, z, hem, p.skirt === "tunic" ? 0.3 : 0.6);
        return sh > 0.01 ? [...base.map((q): Weight => ({ bone: q.bone, w: q.w * (1 - sh) })), { bone: x > 0 ? "armL" : "armR", w: sh }] : base;
    }, (x, y, z, t) => {
        const c = cloth(p.skirt === "tunic" ? 0.2 : 0.8)(x, y, z, t);
        // A paler band near the hem.
        const band = smooth(0.012, 0.004, Math.abs(y - hem - 0.05)) * 0.5;
        return { r: c.r + (p.under.r - c.r) * band, g: c.g + (p.under.g - c.g) * band, b: c.b + (p.under.b - c.b) * band };
    }, p.seed);
    // Collar of the shirt beneath.
    f.tube([{ x: 0, y: 1.445, z: -0.008, a: 0.068, b: 0.07 }, { x: 0, y: 1.472, z: -0.006, a: 0.06, b: 0.062, fold: 0.03 }, { x: 0, y: 1.478, z: -0.006, a: 0.064, b: 0.066, fold: 0.03 }], 20, 5, 6, p.under, (_x, y) => [{ bone: "chest", w: smooth(1.49, 1.44, y) }, { bone: "neck", w: smooth(1.44, 1.49, y) }]);
    if (p.skirt === "gown") f.tube([{ x: 0, y: 0.16, z: 0, a: wide * 0.86, b: wide * 0.79, fold: 0.05 }, { x: 0, y: 0.04, z: 0, a: wide * 0.9, b: wide * 0.83, fold: 0.06 }], 46, 3, 9, p.under, (x, y, z) => skirtWeight(x, y, z, hem, 0.6), cloth(1), p.seed);

    // Belt, buckle and purse.
    const by = 1.035;
    f.tube([{ x: 0, y: by + 0.022, z: 0.003, a: 0.166 * g * (woman ? 0.92 : 1), b: 0.13 * g }, { x: 0, y: by, z: 0.003, a: 0.17 * g * (woman ? 0.92 : 1), b: 0.134 * g }, { x: 0, y: by - 0.022, z: 0.003, a: 0.172 * g * (woman ? 0.93 : 1), b: 0.136 * g }], 40, 4, 0, p.belt, (_x, y) => torso(y));
    f.sculpt((x, y, z) => egg(x, y, z, 0.128 * g, by - 0.075, 0.095 * g, 0.042, 0.055, 0.03), new Vector3(0.06, by - 0.16, 0.02), new Vector3(0.22, by, 0.18), 0.014, { r: p.belt.r * 1.25, g: p.belt.g * 1.2, b: p.belt.b * 1.1 }, (_x, y) => torso(Math.max(y, 0.97)));

    // Sleeves, forearms and hands.
    for (const s of [1, -1]) {
        const k = s > 0 ? "L" : "R", w = armWeight(k, s);
        const along = (t: number, a: number, b: number, fold = 0): Ring => {
            const e = 0.52;
            const q = t < e ? t / e : (t - e) / (1 - e), A = t < e ? J.arm : J.elbow, B = t < e ? J.elbow : J.wrist;
            return { x: (A[0] + (B[0] - A[0]) * q) * s, y: A[1] + (B[1] - A[1]) * q, z: A[2] + (B[2] - A[2]) * q, a, b, fold };
        };
        const ax = ((J.wrist[0] - J.arm[0]) * s) / 0.517, ay = (J.wrist[1] - J.arm[1]) / 0.517;
        const cut = p.sleeve === "rolled" ? 0.6 : 0.97, c = p.sleeve === "rolled" ? 0.064 : 0.05;
        // A rounded cap sits inside the shoulder, then the sleeve gathers toward the elbow.
        f.limb([along(-0.105, 0.008, 0.01), along(-0.085, 0.044, 0.048), along(-0.03, 0.066, 0.07), along(0.06, 0.071 * g, 0.075 * g), along(0.17, 0.066 * g, 0.07 * g), along(0.34, 0.057 * g, 0.061 * g, 0.03), along(0.5, 0.053, 0.057, 0.055),
            along(Math.min(0.62, cut - 0.02), 0.053, 0.055, 0.045), along(cut, c, c, 0.02)], ax, ay, 14, 20, 4, p.coat, w, cloth(0), s + p.seed);
        if (p.sleeve === "rolled") f.limb([along(cut - 0.05, 0.06, 0.06), along(cut - 0.02, 0.068, 0.068), along(cut + 0.02, 0.065, 0.065), along(cut + 0.03, 0.046, 0.046)], ax, ay, 18, 6, 0, p.under, w);
        else f.limb([along(0.92, 0.05, 0.05), along(0.985, 0.047, 0.047, 0.02), along(1.0, 0.034, 0.034)], ax, ay, 16, 5, 5, p.under, w);
        const d = new Vector3((J.tip[0] - J.wrist[0]) * s, J.tip[1] - J.wrist[1], J.tip[2] - J.wrist[2]).normalize();
        const hx = J.wrist[0] * s, hy = J.wrist[1], hz = J.wrist[2];
        f.sculpt((x, y, z) => {
            let q = capsule(x, y, z, J.elbow[0] * s, J.elbow[1], J.elbow[2], hx, hy, hz, 0.041, 0.028);
            q = blend(q, capsule(x, y, z, hx + d.x * 0.03, hy + d.y * 0.03, hz, hx + d.x * 0.066, hy + d.y * 0.066, hz + 0.004, 0.037, 0.037), 0.03);
            // Fingers curl forward a little; the thumb stands off.
            for (let i = 0; i < 4; i++) {
                const o = (i - 1.5) * 0.018;
                q = blend(q, capsule(x, y, z, hx + d.x * 0.075, hy + d.y * 0.075, hz + o, hx + d.x * 0.125 - 0.004 * s, hy + d.y * 0.125, hz + o * 1.1 + 0.012, 0.0125, 0.0095), 0.009);
            }
            return blend(q, capsule(x, y, z, hx + d.x * 0.03, hy + d.y * 0.03, hz + 0.03, hx + d.x * 0.075 - 0.01 * s, hy + d.y * 0.075, hz + 0.052, 0.0145, 0.011), 0.014);
        }, new Vector3(Math.min(hx - 0.2 * (s > 0 ? 1 : -0.6), hx + 0.12 * s), hy - 0.16, -0.075), new Vector3(Math.max(hx + 0.12, hx + 0.2 * (s > 0 ? 0.6 : 1)), hy + 0.24, 0.09), 0.0112, p.skin, w);
    }

    // Head: skull, cheeks, brow, nose, jaw and ears from one blended field.
    const hy = 1.625, jaw = woman || p.child === true ? 0.9 : 1.04;
    const skull = (x: number, y: number, z: number): number => {
        const m = Math.abs(x);
        let q = egg(x, y, z, 0, hy + 0.022, -0.012, 0.082, 0.098, 0.098);
        q = blend(q, egg(x, y, z, 0, hy - 0.055, 0.026, 0.058 * jaw, 0.062, 0.064), 0.05);
        q = blend(q, egg(m, y, z, 0.038, hy - 0.03, 0.055, 0.03, 0.028, 0.028), 0.03);
        q = blend(q, capsule(m, y, z, 0.016, hy + 0.0205, 0.078, 0.05, hy + 0.0265, 0.062, 0.0115, 0.0105), 0.026);
        q = blend(q, capsule(x, y, z, 0, 1.44, -0.014, 0, 1.55, -0.008, 0.05, 0.046), 0.03);
        q = carve(q, egg(m, y, z, 0.034, hy + 0.004, 0.098, 0.018, 0.012, 0.018), 0.014);
        q = blend(q, capsule(x, y, z, 0, hy + 0.012, 0.085, 0, hy - 0.026, 0.106, 0.009, 0.0145), 0.012);
        q = blend(q, egg(m, y, z, 0.011, hy - 0.03, 0.095, 0.009, 0.008, 0.01), 0.008);
        q = blend(q, egg(x, y, z, 0, hy - 0.058, 0.083, 0.024, 0.0075, 0.012), 0.008);
        q = blend(q, egg(x, y, z, 0, hy - 0.093, 0.072, 0.02 * jaw, 0.016, 0.016), 0.02);
        q = blend(q, egg(m, y, z, 0.085, hy - 0.004, -0.008, 0.011, 0.026, 0.017), 0.008);
        return q;
    };
    const headWeight: Weigh = (_x, y) => [{ bone: "chest", w: smooth(1.49, 1.44, y) }, { bone: "neck", w: smooth(1.44, 1.49, y) * smooth(1.56, 1.5, y) }, { bone: "head", w: smooth(1.5, 1.56, y) }];
    f.sculpt(skull, new Vector3(-0.115, 1.43, -0.13), new Vector3(0.115, 1.76, 0.135), 0.0084, p.skin, headWeight, (x, y, z, t) => {
        const m = Math.abs(x);
        const blush = 0.55 * smooth(0.034, 0.0, Math.hypot(m - 0.044, y - hy + 0.032, z - 0.07)) + 0.45 * smooth(0.022, 0.004, Math.hypot(x, y - hy + 0.027, z - 0.112));
        const lips = smooth(0.012, 0.004, Math.abs(y - hy + 0.058)) * smooth(0.03, 0.018, m) * smooth(0.06, 0.08, z);
        const r = blush * 0.35 + lips * 0.75;
        const stub = p.beard > 0 && p.beard < 0.4 ? smooth(hy - 0.02, hy - 0.06, y) * smooth(-0.02, 0.04, z) * 0.35 : 0;
        return { r: t.r * (1 + 0.05 * r) * (1 - stub), g: t.g * (1 - 0.42 * r) * (1 - stub), b: t.b * (1 - 0.42 * r) * (1 - stub) };
    });
    const head = one("head");
    for (const s of [1, -1]) {
        f.sculpt((x, y, z) => egg(x, y, z, 0.034 * s, hy + 0.003, 0.0745, 0.0135, 0.0125, 0.0135), new Vector3(0.034 * s - 0.02, hy - 0.016, 0.055), new Vector3(0.034 * s + 0.02, hy + 0.022, 0.095), 0.0045, hex(0xe9e2d6), head, (x, y, z, t) => {
            const d = Math.hypot(x - 0.0335 * s, y - hy - 0.0015);
            void z;
            // Upper and lower lids keep the look calm.
            if (y > hy + 0.0078) return { r: p.skin.r * 0.62, g: p.skin.g * 0.54, b: p.skin.b * 0.5 };
            if (y < hy - 0.0055) return { r: p.skin.r * 0.8, g: p.skin.g * 0.72, b: p.skin.b * 0.68 };
            return d < 0.0068 ? hex(0x1c130d) : d < 0.0088 ? hex(0x4a3524) : t;
        });
        f.sculpt((x, y, z) => capsule(x, y, z, 0.016 * s, hy + 0.0245, 0.0935, 0.049 * s, hy + 0.0315, 0.0765, 0.0046, 0.003), new Vector3(Math.min(0.01 * s, 0.062 * s), hy + 0.012, 0.06), new Vector3(Math.max(0.01 * s, 0.062 * s), hy + 0.044, 0.105), 0.0045, { r: p.hair.r * 0.8, g: p.hair.g * 0.8, b: p.hair.b * 0.8 }, head);
    }

    // Hair.
    const covered = p.hat === "coif" || p.hat === "hood" || p.hat === "cowl";
    if (!covered) {
        f.sculpt((x, y, z) => {
            const strand = (p.long ? 0.0026 : 0.0048) * Math.sin(Math.atan2(x, z) * (p.long ? 26 : 34) + y * (p.long ? 9 : 30)) + (p.long ? 0.003 : 0.005) * noise2(x * 38 + p.seed, z * 38 + y * 22);
            let q = egg(x, y, z, 0, hy + 0.034, -0.022, 0.093, 0.101, 0.106) + strand;
            if (p.long) q = blend(blend(q, capsule(x, y, z, 0, hy + 0.0, -0.06, 0, hy - 0.17, -0.085, 0.082, 0.05) + strand, 0.05), capsule(Math.abs(x), y, z, 0.078, hy + 0.03, 0.02, 0.072, hy - 0.13, 0.004, 0.022, 0.016) + strand, 0.03);
            // Trim it away from the face.
            const line = p.long ? hy + 0.07 - 0.23 * smooth(0.034, 0.078, Math.abs(x)) : hy + 0.05 - 0.09 * smooth(0.045, 0.085, Math.abs(x)) - 0.03 * smooth(0.02, -0.06, z);
            const face = Math.min(z + 0.012, 0.2);
            q = Math.max(q, Math.min(face, line - y) * 0.9);
            return Math.max(q, (p.long ? hy - 0.2 : hy - 0.075) - y);
        }, new Vector3(-0.125, hy - 0.22, -0.17), new Vector3(0.125, hy + 0.16, 0.12), 0.0112, p.hair, (_x, y) => [{ bone: "head", w: smooth(hy - 0.2, hy - 0.05, y) + 0.001 }, { bone: "chest", w: smooth(hy - 0.05, hy - 0.2, y) * 0.7 }], (x, y, z, t) => {
            const n = 0.82 + 0.4 * noise2(Math.atan2(x, z) * 9, y * 9) * 0.5 + 0.18 * smooth(hy, hy + 0.12, y);
            return { r: t.r * n, g: t.g * n, b: t.b * n };
        });
        if (woman && !p.long) f.sculpt((x, y, z) => egg(x, y, z, 0, hy + 0.05, -0.128, 0.048, 0.046, 0.04) + 0.004 * Math.sin(y * 260 + x * 90), new Vector3(-0.07, hy - 0.02, -0.19), new Vector3(0.07, hy + 0.12, -0.07), 0.009, p.hair, head);
    }
    if (p.beard > 0.4) {
        f.sculpt((x, y, z) => {
            const rough = 0.006 * noise2(x * 60 + p.seed, y * 50) + 0.003 * Math.sin(x * 260);
            let q = egg(x, y, z, 0, hy - 0.072 - 0.03 * p.beard, 0.045, 0.066, 0.05 + 0.045 * p.beard, 0.056) + rough;
            q = Math.max(q, -(egg(x, y, z, 0, hy - 0.052, 0.092, 0.026, 0.0085, 0.04)));
            q = blend(q, capsule(Math.abs(x), y, z, 0.005, hy - 0.041, 0.099, 0.034, hy - 0.05, 0.083, 0.0095, 0.006) + rough * 0.5, 0.006);
            return Math.max(q, Math.max(y - (hy - 0.026 - 0.25 * smooth(0.03, 0.0, Math.abs(x)) * smooth(0.09, 0.1, z) * 0.02), -z - 0.012));
        }, new Vector3(-0.09, hy - 0.24, -0.04), new Vector3(0.09, hy + 0.0, 0.13), 0.0098, p.hair, head);
    }

    // Hats.
    const ht = p.hatTint;
    if (p.hat === "straw" || p.hat === "felt") {
        const brim = p.hat === "straw" ? 0.215 : 0.15, top = p.hat === "straw" ? 0.085 : 0.12;
        const droop = (u: number, v: number): number => (p.hat === "straw" ? 0.012 * Math.sin(u * 12.566 + p.seed) * v * v - 0.012 * v : 0.03 * Math.cos(u * 6.283) ** 2 * v);
        f.tube([{ x: 0, y: hy + 0.062, z: -0.014, a: 0.1, b: 0.112 }, { x: 0, y: hy + 0.06, z: -0.01, a: brim * 0.75, b: brim * 0.78 }, { x: 0, y: hy + 0.056, z: -0.008, a: brim, b: brim * 1.02 }, { x: 0, y: hy + 0.048, z: -0.008, a: brim * 0.99, b: brim }, { x: 0, y: hy + 0.05, z: -0.014, a: 0.095, b: 0.108 }], 34, 9, 0, ht, head, (x, y, z, t) => {
            void y;
            const w = p.hat === "straw" ? 0.86 + 0.22 * Math.sin(Math.hypot(x, z) * 420) * 0.5 + 0.1 * noise2(x * 40, z * 40) : 1 + 0.1 * noise2(x * 20, z * 20);
            return { r: t.r * w, g: t.g * w, b: t.b * w };
        }, 0, droop);
        f.tube([{ x: 0, y: hy + 0.05, z: -0.014, a: 0.1, b: 0.112 }, { x: 0, y: hy + 0.09, z: -0.014, a: 0.097, b: 0.109 }, { x: 0, y: hy + 0.06 + top, z: -0.016, a: 0.078, b: 0.088, fold: p.hat === "felt" ? 0.05 : 0 }, { x: 0, y: hy + 0.072 + top, z: -0.016, a: 0.045, b: 0.05 }, { x: 0, y: hy + 0.074 + top, z: -0.016, a: 0.002, b: 0.002 }], 30, 12, 3, ht, head, (x, y, z, t) => {
            const w = p.hat === "straw" ? 0.88 + 0.12 * Math.sin(y * 640) : 1 + 0.1 * noise2(x * 20, z * 20);
            const band = smooth(0.016, 0.011, Math.abs(y - hy - 0.075));
            return { r: t.r * w * (1 - band) + p.coat.r * 0.7 * band, g: t.g * w * (1 - band) + p.coat.g * 0.7 * band, b: t.b * w * (1 - band) + p.coat.b * 0.7 * band };
        });
    } else if (covered) {
        const deep = p.hat === "coif" ? 0 : 1;
        f.sculpt((x, y, z) => {
            const wr = 0.0035 * Math.sin(y * 70 + Math.abs(x) * 60 + p.seed) + 0.004 * noise2(x * 26, y * 26 + z * 20);
            let q = egg(x, y, z, 0, hy + 0.02, -0.02, 0.099 + 0.012 * deep, 0.118 + 0.014 * deep, 0.112 + 0.012 * deep) + wr;
            q = blend(q, capsule(x, y, z, 0, hy - 0.05, -0.03, 0, hy - 0.14, -0.02, 0.085 + 0.012 * deep, 0.07 + 0.03 * deep) + wr, 0.05);
            if (p.hat === "hood") q = blend(q, capsule(x, y, z, 0, hy + 0.1, -0.07, 0, hy + 0.05, -0.2, 0.05, 0.018), 0.06);
            // Open at the face, hollow inside.
            const hole = egg(x, y, z, 0, hy - 0.022, 0.12, 0.066 + 0.004 * deep, 0.088, 0.115);
            q = carve(q, hole, 0.012);
            return Math.max(q, hy - (p.hat === "coif" ? 0.1 : 0.17) - y);
        }, new Vector3(-0.14, hy - 0.2, -0.25), new Vector3(0.14, hy + 0.18, 0.13), 0.0125, ht, (_x, y) => [{ bone: "head", w: smooth(hy - 0.17, hy - 0.06, y) + 0.001 }, { bone: "chest", w: smooth(hy - 0.06, hy - 0.17, y) }], cloth(0));
        if (deep > 0) f.tube([{ x: 0, y: 1.505, z: -0.012, a: 0.082, b: 0.082, fold: 0.02 }, { x: 0, y: 1.46, z: -0.01, a: 0.142, b: 0.112, fold: 0.03 }, { x: 0, y: 1.405, z: -0.006, a: 0.212, b: 0.142 * g, fold: 0.03 }, { x: 0, y: 1.32, z: 0, a: 0.234, b: 0.158 * g, fold: 0.05 }], 40, 12, 8, ht, (x, y) => {
            const a = smooth(0.13, 0.2, Math.abs(x)) * 0.35;
            return [...torso(y).map((q): Weight => ({ bone: q.bone, w: q.w * (1 - a) })), { bone: x > 0 ? "armL" : "armR", w: a }];
        }, cloth(0), p.seed);
    }
    if (p.shawl !== undefined) {
        f.tube([{ x: 0, y: 1.478, z: -0.016, a: 0.082, b: 0.08, fold: 0.03 }, { x: 0, y: 1.435, z: -0.012, a: 0.165, b: 0.112, fold: 0.03 }, { x: 0, y: 1.36, z: -0.006, a: 0.218, b: 0.142, fold: 0.04 }, { x: 0, y: 1.25, z: -0.01, a: 0.228, b: 0.162, fold: 0.06 }], 44, 14, 7, p.shawl, (x, y) => {
            const a = smooth(0.13, 0.2, Math.abs(x)) * 0.4;
            return [...torso(y).map((q): Weight => ({ bone: q.bone, w: q.w * (1 - a) })), { bone: x > 0 ? "armL" : "armR", w: a }];
        }, cloth(0), p.seed + 1, (u, v) => -0.09 * v * Math.pow(Math.max(0, Math.sin(u * 6.283)), 3));
    }
    if (p.apron !== undefined) {
        // Front panel only: a sheet held off the garment.
        const low = p.skirt === "gown" ? 0.24 : 0.5, tint = p.apron;
        const part: Ring[] = [];
        for (let i = 0; i <= 8; i++) {
            const y = 1.03 + (low - 1.03) * (i / 8);
            let k = 0;
            while (k < rings.length - 2 && rings[k + 1].y > y) k++;
            const a = rings[k], b = rings[k + 1], t = clamp((a.y - y) / (a.y - b.y), 0, 1);
            part.push({ x: 0, y, z: 0.004, a: (a.a + (b.a - a.a) * t) * 1.05 + 0.012, b: (a.b + (b.b - a.b) * t) * 1.06 + 0.014, fold: (a.fold ?? 0) + ((b.fold ?? 0) - (a.fold ?? 0)) * t });
        }
        f.panel(part, p.skirt === "tunic" ? 7 : 9, tint, (x, y, z) => skirtWeight(x, y, z, hem, 0.45), cloth(0.6), p.seed);
    }
    const root = f.finish(p.name, 0.32);
    root.scale.setScalar(p.height / 1.72);
    return root;
}

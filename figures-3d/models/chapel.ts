// Chapel of the ford: nave, porch and a west tower with an open belfry. The front (+Z) is the south side.
import { Object3D, Vector3 } from "three";
import { noise2, smooth } from "../src/world/noise";
import { hex, Model, Tint } from "./lib/kit";
import { Anchor, lantern, marker } from "./lib/house";
import { ashlar, beam, board, crook, cut, gap, hewn, log, merge, plate, rubble, shaded, times } from "./lib/build";
import { Pitched, pitchedTop, shake, shakeTint, shingleRoof } from "./lib/roof";
import { door, Hole, iron, stoneStorey } from "./lib/walls";

const lancet = (side: number, x: number, y: number): Hole => ({ side, at: gap(x, y, 0.66, 2.0, true), window: { bars: 1, glass: true, glow: 0.85 } });

/** Four steep shingled faces rising to a point, flared at the foot. */
function spire(m: Model, y: number, w: number, h: number, t: Tint, wood: Tint): void {
    const r = m.rng, n = new Vector3(), up = new Vector3(), o = new Vector3(), half = w / 2, slope = Math.hypot(h, half), show = 0.21, rows = Math.ceil(slope / show);
    const out = (v: number): number => half * (1 - v) + Math.pow(1 - v, 8) * 0.34;
    for (let f = 0; f < 4; f++) {
        const a = f * Math.PI * 0.5, c = Math.cos(a), s = Math.sin(a);
        for (let j = 0; j < rows; j++) {
            const v0 = (j * show) / slope, v1 = Math.min(1, v0 + (show * 2.1) / slope), reach = out(v0);
            let u = -reach - r.next() * 0.1;
            while (u < reach) {
                const next = u + 0.15 * r.range(0.65, 1.4), left = Math.max(u, -reach), sw = Math.min(next, reach) - left, mid = left + sw / 2;
                u = next;
                const o0 = out(v0), o1 = out(v1), pull = mid * (1 - o1 / o0);
                if (sw < 0.035) continue;
                o.set(mid * c + o0 * s, y + h * v0, -mid * s + o0 * c);
                // Every shingle leans in with the hips.
                up.set(-(o0 - o1) * s - pull * c, h * (v1 - v0), -(o0 - o1) * c + pull * s);
                const l = up.length();
                if (l < 0.04) continue;
                up.multiplyScalar(1 / l);
                n.set(h * (v1 - v0) * s, o0 - o1, h * (v1 - v0) * c).normalize();
                shake(m, o, up, n, Math.min(sw, reach * 1.8 + 0.03), l, 0.02, 0.045, r.next() * 0.012, shakeTint(m, t, smooth(0.25, 0, v0), 0.4));
            }
        }
        const p: number[] = [];
        for (const v of [0, 0.05, 0.12, 0.25, 0.6, 1]) p.push((c + s) * (out(v) + 0.012), y + h * v, (c - s) * (out(v) + 0.012));
        hewn(m, p, 0.12, 0.07, wood, c + s, 0.4, c - s, { ends: "", step: 9, back: false });
    }
    // Eave boards under the flare.
    const dark = times(wood, 0.5), e = out(0) + 0.035;
    plate(m, "oak", 2, 2, [-e, y + 0.012, -e, e, y + 0.012, -e, -e, y + 0.012, e, e, y + 0.012, e], [9.1 / 16, 0, 9.1 / 16, 1.6, 9.9 / 16, 0, 9.9 / 16, 1.6], [dark, dark, dark, dark], false, 0.02);
}

export default function bake(): Object3D {
    const m = new Model(53), list: Anchor[] = [];
    const stone = hex(0xa89f8d), dressed = hex(0xb8ae98), oak = hex(0x7a6954), slate = hex(0x837d76), L = 11.5, D = 6.6, H = 4.3, thick = 0.62;
    const roof: Pitched = { x0: -L / 2 - 0.24, x1: L / 2 + 0.24, front: D / 2 + 0.38, back: -D / 2 - 0.38, eaveFront: H - 0.24, eaveBack: H - 0.24, ridge: H + 4.5, ridgeZ: 0, sag: 0.09, seed: 3.3 };
    const damp = (side: number, _x: number, y: number): Tint => { const k = side === 2 ? 0.16 : 0.05 * (1 + noise2(y, side)); return { r: 1 - k, g: 1 - k * 0.7, b: 1 - k * 1.1 }; };
    // Nave.
    const holes: Hole[] = [lancet(0, -1.5, 2.45), lancet(0, 1.6, 2.45), lancet(0, 4.2, 2.45), lancet(2, -4.2, 2.45), lancet(2, -1.4, 2.45), lancet(2, 1.6, 2.45), { side: 1, at: gap(0, 2.7, 1.5, 2.7, true), window: { bars: 3, glass: true, glow: 1 } }, { side: 0, at: gap(-4.1, 1.2, 1.2, 2.4, true), sill: false }];
    stoneStorey(m, L, D, -0.9, H, thick, stone, holes, { foot: 0, frame: oak, dressed, shade: damp, ring: 0.25, peak: (z) => pitchedTop(roof, L / 2, z) - 0.1 });
    m.frame(-4.1, 0, D / 2, 0);
    door(m, 0, 0.0, 1.16, 2.36, -0.36, oak, { straps: true, leaf: hex(0x6b5038), frame: false, glow: 0.8 });
    m.frame(0, 0, 0, 0);
    // A corbel table under the eaves, and buttresses in three stages with weathered tops.
    for (const side of [1, -1]) {
        for (let i = 0; i < 14; i++) ashlar(m, -L / 2 + 0.55 + i * 0.81, H - 0.34, side * (D / 2 + 0.09), 0.2, 0.26, 0.24, dressed, (side > 0 ? "f" : "k") + "lrb", { round: 0.05 });
        for (const x of [-2.75, 0.05, 2.9, 5.45]) {
            const stages = [[-0.8, 1.45, 0.92], [1.45, 2.75, 0.68], [2.75, 3.6, 0.44]];
            for (const q of stages) {
                const n = Math.round((q[1] - q[0]) / 0.33), h = (q[1] - q[0]) / n;
                cut(m, 0.6, q[1] - q[0], q[2], 0.003, times(stone, 1.12), (side > 0 ? "f" : "k") + "lr", true, (a, b, c, o) => o.set(x + a * 0.985, (q[0] + q[1]) / 2 + b, side * (D / 2 + q[2] / 2 - 0.036) + c));
                for (let k = 0; k < n; k++) ashlar(m, x, q[0] + (k + 0.5) * h, side * (D / 2 + q[2] / 2 - 0.03), 0.6 + 0.02 * (k % 2), h - 0.008, q[2] + 0.06, k % 3 === 0 ? dressed : stone, (side > 0 ? "f" : "k") + "lr", { round: 0.016 });
                // Sloping cap stone.
                const c = times(dressed, 0.92), y = q[1], z0 = side * (D / 2 + q[2] + 0.03), z1 = side * (D / 2 + (q[2] > 0.5 ? q[2] - 0.26 : 0)), up = q[2] > 0.5 ? 0.24 : 0.42;
                plate(m, "rubble", 2, 2, side > 0 ? [x - 0.33, y, z0, x + 0.33, y, z0, x - 0.33, y + up, z1, x + 0.33, y + up, z1] : [x + 0.33, y, z0, x - 0.33, y, z0, x + 0.33, y + up, z1, x - 0.33, y + up, z1], [64, 0, 64.7, 0, 64, 0.4, 64.7, 0.4], [c, c, c, c], false, 0.02);
                for (const e of [-1, 1]) plate(m, "rubble", 2, 2, [x + e * 0.31, y, z0, x + e * 0.31, y, z1, x + e * 0.31, y, z0, x + e * 0.31, y + up, z1], [64, 0, 64.3, 0, 64, 0, 64.3, 0.3], [c, c, c, c], e * side < 0, 0.02);
            }
        }
    }
    shingleRoof(m, roof, slate, { slate: true, wide: 0.3, show: 0.23, thick: 0.028, barge: hex(0x6f6355), moss: 0.9, tails: false });
    // Porch: low walls, an open oak front and stone slates of its own.
    const px = -4.1, pz = D / 2, long = 2.1;
    for (const e of [-1, 1]) {
        m.frame(px + e * 1.28, 0, pz + long / 2, (e * Math.PI) / 2);
        rubble(m, -long / 2, long / 2, -0.4, 1.42, 0, stone, { foot: 0, ends: 0.05 });
        m.frame(px + e * 0.92, 0, pz + long / 2, (-e * Math.PI) / 2);
        rubble(m, -long / 2, long / 2, -0.4, 1.42, 0, times(stone, 0.9), { bare: true });
        m.frame(px, 0, pz, 0);
        for (let k = 0; k < 6; k++) ashlar(m, e * 1.1, -0.18 + k * 0.29, long - 0.1, 0.38, 0.282, 0.4 - 0.1 * (k % 2), dressed, "flrt", { round: 0.03 });
        beam(m, e * 1.1, 1.5, -0.05, e * 1.1, 1.5, long + 0.14, 0.2, 0.2, oak, 1, 0);
        crook(m, e * 1.08, 1.5, e * 0.02, 2.62, long - 0.02, e * -0.2, 0.17, 0.15, oak, { ends: "" });
        beam(m, e * 1.2, 1.58, long, 0, 2.98, long, 0.16, 0.13, oak, 0, 1, 0, { ends: "" });
        board(m, e * 0.75, 0.47, 0.08, e * 0.75, 0.47, long - 0.3, 0.32, 0.055, hex(0x8d7e69), 0, 0, 1);
        for (const z of [0.35, 1.45]) ashlar(m, e * 0.76, 0.22, z, 0.28, 0.44, 0.2, stone, "fklr", { round: 0.03 });
    }
    m.frame(px, 0, pz, 0);
    beam(m, -1.15, 1.52, long, 1.15, 1.52, long, 0.17, 0.16, oak);
    m.frame(px, 0, pz, -Math.PI / 2);
    shingleRoof(m, { x0: 0.02, x1: long + 0.32, front: 1.52, back: -1.52, eaveFront: 1.38, eaveBack: 1.38, ridge: 3.18, ridgeZ: 0, sag: 0.02, seed: 8.1 }, slate, { slate: true, wide: 0.26, show: 0.2, thick: 0.026, barge: hex(0x6f6355), moss: 0.8, tails: false });
    m.frame(px, 0, pz, 0);
    ashlar(m, 0, -0.085, 1.4, 2.0, 0.22, 2.6, dressed, "fklrt", { plain: true, round: 0.04 });
    ashlar(m, 0, -0.32, 2.9, 2.4, 0.22, 0.8, dressed, "fklrt", { plain: true, round: 0.05 });
    lantern(m, 0, 2.05, 1.75, list, "lamp_porch");

    // Tower at the west end.
    const tw = 4.3, tx = -L / 2 - tw / 2 + 0.55, th = 9.4, tower = new Model(54), slit = (side: number, y: number): Hole => ({ side, at: gap(0, y, 0.5, 1.5, true), window: { bars: 1, glass: true, glow: 0.6 } }), sound = (side: number): Hole => ({ side, at: gap(0, 7.9, 1.25, 1.95, true), sill: true });
    stoneStorey(tower, tw, tw, -1.0, th, 0.7, stone, [slit(0, 4.0), slit(3, 3.2), sound(0), sound(1), sound(2), sound(3)], { foot: 0, frame: oak, dressed, shade: damp, ring: 0.24, inside: true });
    for (const y of [2.55, 6.35, th]) for (let s = 0; s < 4; s++) {
        tower.frame((tw / 2) * Math.sin(s * Math.PI * 0.5), 0, (tw / 2) * Math.cos(s * Math.PI * 0.5), s * Math.PI * 0.5);
        for (let i = 0; i < 6; i++) ashlar(tower, -tw / 2 + (i + 0.5) * (tw / 6), y, 0.0, tw / 6 - 0.004, 0.17, 0.28, dressed, "ftb" + (i === 0 ? "l" : "") + (i === 5 ? "r" : ""), { round: 0.04, plain: true });
    }
    tower.frame(0, 0, 0, 0);
    const c = times(oak, 0.6);
    plate(tower, "oak", 2, 2, [-1.6, 6.5, 1.6, 1.6, 6.5, 1.6, -1.6, 6.5, -1.6, 1.6, 6.5, -1.6], [8.1 / 16, 0, 8.1 / 16, 1.2, 8.9 / 16, 0, 8.9 / 16, 1.2], [c, c, c, c], false, 0.02);
    for (const z of [-0.5, 0.5]) beam(tower, -1.62, 8.75, z, 1.62, 8.75, z, 0.2, 0.2, oak);
    spire(tower, th + 0.1, tw + 0.36, 6.4, hex(0x7a6a58), oak);
    log(tower, [0, th + 6.2, 0, 0, th + 6.75, 0], 0.16, oak, { sides: 7, taper: 0.4 });
    tower.pole("metal", 0, th + 6.6, 0, 0, th + 8.1, 0, 0.05, iron);
    tower.beam("metal", -0.4, th + 7.6, 0, 0.4, th + 7.6, 0, 0.06, 0.04, iron);
    for (const e of [-1, 1]) for (const k of [-1, 1]) tower.beam("metal", e * 0.05, th + 7.6 + k * 0.05, 0, e * 0.2, th + 7.6 + k * 0.2, 0, 0.025, 0.025, iron);
    merge(m, tower, tx, 0, 0);
    list.push({ name: "bell", x: tx, y: 8.72, z: 0 });
    m.frame(0, 0, 0, 0);
    m.settle(0.03, 2);
    const root = shaded(m, "chapel", { radius: 2.8 });
    marker(root, list);
    console.log("chapel", m.triangles());
    return root;
}

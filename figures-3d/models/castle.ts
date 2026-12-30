// The castle up the valley, seen from half a kilometre off: a square keep of the old lords inside a newer ring of drum towers. Front is +Z.
import { Object3D, Vector3 } from "three";
import { noise2, smooth } from "../src/world/noise";
import { hex, Model, Tint } from "./lib/kit";
import { mixTint, plate, shaded, times } from "./lib/build";
import { dark, iron } from "./lib/walls";

export default function bake(): Object3D {
    const m = new Model(101), r = m.rng, stone = hex(0x8f897d), old = hex(0x99907f), roofs = hex(0x5c534a), wood = hex(0x6f6152);
    /** Rain streaks, darker feet, paler patches where the wall was mended. Sizes in metres. */
    const weather = (t: Tint, u: number, y: number, top: number, seed: number): Tint => {
        const streak = Math.max(0, noise2(u * 0.9 + seed, y * 0.05 + seed)) * smooth(top - 14, top, y), damp = smooth(7, -4, y + 3 * noise2(u * 0.2, seed));
        const k = 1 + 0.14 * noise2(u * 0.22 + seed, y * 0.3) + 0.1 * noise2(u * 0.7, y * 0.8 + seed) - 0.34 * streak;
        return mixTint(times(t, k), { r: 0.1, g: 0.105, b: 0.065 }, damp * 0.5);
    };
    const merlon = (x: number, y: number, z: number, w: number, d: number, turn: number, t: Tint): void => m.block("rubble", x, y + 0.75, z, w, 1.5, d, times(t, 0.8), turn, 0, true);
    /** Round tower, a little wider at the foot. */
    const drum = (x: number, z: number, d: number, h: number, t: Tint, kind: "open" | "cone" | "hoard"): void => {
        const n = 20, ys = [-14, -4, 0, 2.5, 5.5, 8.5, 11.5, 14.5, 17.5, 20.5].filter((y) => y < h - 1), pos: number[] = [], uv: number[] = [], col: Tint[] = [], seed = r.next() * 40, R = d / 2;
        ys.push(h);
        m.frame(x, 0, z, 0);
        for (const y of ys) for (let i = 0; i <= n; i++) {
            const a = (i / n) * Math.PI * 2, k = R * (1 + 0.16 * smooth(4, -6, y)) + 0.1 * noise2(i * 0.8 + seed, y * 0.4);
            pos.push(Math.sin(a) * k, y, Math.cos(a) * k);
            uv.push(a * R * 0.45, y * 0.45);
            col.push(weather(t, a * R, y, h, seed));
        }
        plate(m, "rubble", ys.length, n + 1, pos, uv, col, false, 0.3);
        for (let i = 0; i < 6; i++) {
            const a = -1.5 + i * 0.6 + r.spread(0.2), y = h * r.range(0.3, 0.78);
            m.frame(x + Math.sin(a) * R, 0, z + Math.cos(a) * R, a);
            dark(m, -0.22, 0.22, y, y + 1.7, 0.12, r.chance(0.4) ? 1 : 0.1, true);
        }
        m.frame(x, 0, z, 0);
        const lip = R + 0.35, ring = (y0: number, y1: number, r0: number, r1: number, look: string, a: Tint, b: Tint): void => {
            const p: number[] = [], q: number[] = [], c: Tint[] = [], rows = 4;
            for (let k = 0; k <= rows; k++) for (let i = 0; i <= n; i++) {
                const g = (i / n) * Math.PI * 2, f = r0 + (r1 - r0) * (k / rows);
                p.push(Math.sin(g) * f, y0 + (y1 - y0) * (k / rows), Math.cos(g) * f);
                q.push(look === "oak" ? (8.2 + 0.6 * ((i * 0.37) % 1)) / 16 : 128 + g * lip * 0.4, k * 0.6);
                c.push(times(mixTint(a, b, k / rows), 1 + 0.2 * noise2(i * 1.7 + seed, k * 1.3)));
            }
            plate(m, look, rows + 1, n + 1, p, q, c, false, 0.2);
        };
        if (kind === "hoard") {
            // A timber gallery hangs outside the parapet, ready for trouble.
            ring(h - 1.6, h - 0.9, R, R + 1.25, "oak", times(wood, 0.4), times(wood, 0.6));
            ring(h - 0.9, h + 1.9, R + 1.25, R + 1.25, "oak", wood, wood);
            ring(h + 1.7, h + 1.9 + d * 0.72, R + 1.75, 0.05, "rubble", roofs, times(roofs, 1.15));
            for (let i = 0; i < 10; i++) {
                const a = -1.55 + i * 0.34;
                m.frame(x + Math.sin(a) * (R + 1.25), 0, z + Math.cos(a) * (R + 1.25), a);
                dark(m, -0.3, 0.3, h + 0.5, h + 1.0, 0.1, 0, true);
            }
            return;
        }
        ring(h - 0.9, h, R, lip, "rubble", times(t, 0.7), t);
        const count = Math.round(d * 1.35);
        for (let i = 0; i < count; i++) {
            const a = (i / count) * Math.PI * 2;
            merlon(Math.sin(a) * (lip - 0.35), h, Math.cos(a) * (lip - 0.35), 1.15, 0.7, a, t);
        }
        ring(h + 0.1, h + 0.1, lip - 0.2, 0.05, "rubble", times(t, 0.6), times(t, 0.6));
        if (kind === "cone") ring(h + 0.6, h + d * 0.8, R - 0.4, 0.05, "rubble", roofs, times(roofs, 1.2));
    };
    /** Straight wall from a to b, seen from outside on its right, with battlements. */
    const wall = (ax: number, az: number, bx: number, bz: number, h: number, thick: number, t: Tint, low = -14, crown = true): void => {
        const len = Math.hypot(bx - ax, bz - az), turn = Math.atan2(-(bz - az), bx - ax), cols = Math.max(2, Math.round(len / 2.4)), ys = [low, -4, 0, 3, 6, 9, 13, 17, 21, 25].filter((y) => y >= low && y < h - 1), seed = r.next() * 60, pos: number[] = [], uv: number[] = [], col: Tint[] = [];
        ys.push(h);
        m.frame((ax + bx) / 2, 0, (az + bz) / 2, turn);
        for (const y of ys) for (let i = 0; i <= cols; i++) {
            const u = -len / 2 + (len * i) / cols;
            pos.push(u, y, 0.12 * noise2(u * 0.3 + seed, y * 0.3) * (i > 0 && i < cols ? 1 : 0));
            uv.push(u * 0.45, y * 0.45);
            col.push(weather(t, u, y, h, seed));
        }
        plate(m, "rubble", ys.length, cols + 1, pos, uv, col, false, 0.3);
        const c = times(t, 0.75);
        plate(m, "rubble", 2, 2, [-len / 2, h, 0, len / 2, h, 0, -len / 2, h, -thick, len / 2, h, -thick], [64, 0, 70, 0, 64, 2, 70, 2], [c, c, c, c], false, 0.3);
        plate(m, "rubble", 2, 2, [-len / 2, h, -thick, len / 2, h, -thick, -len / 2, 0, -thick, len / 2, 0, -thick], [0, h, len, h, 0, 0, len, 0], [c, c, c, c], false, 0.3);
        if (!crown) return;
        const n = Math.round(len / 2.05);
        for (let i = 0; i < n; i++) merlon(-len / 2 + ((i + 0.5) * len) / n, h, -0.3, 1.2, 0.65, 0, t);
    };
    /** Steep roof over a rectangle; the ridge runs along X of the current frame. */
    const roof = (w: number, d: number, eave: number, ridge: number, hip: number, t: Tint): void => {
        for (const e of [1, -1]) {
            const pos: number[] = [], uv: number[] = [], col: Tint[] = [];
            for (let k = 0; k <= 5; k++) for (let i = 0; i <= 8; i++) {
                const v = k / 5, half = w / 2 - hip * v;
                pos.push((-half + (2 * half * i) / 8) * e, eave + (ridge - eave) * v - 0.25 * Math.sin((i / 8) * Math.PI) * v, e * (d / 2) * (1 - v));
                uv.push(128 + i, k * 1.3);
                col.push(times(t, 1 + 0.18 * noise2(i * 1.3 + e, k * 1.1)));
            }
            plate(m, "rubble", 6, 9, pos, uv, col, false, 0.2);
            const a = (w / 2) * e, g = (w / 2 - hip) * e, c = hip > 0 ? t : times(old, 0.95);
            plate(m, "rubble", 2, 3, [a, eave, (e * d) / 2, a, eave, 0, a, eave, (-e * d) / 2, g, ridge, 0, g, ridge, 0, g, ridge, 0], [64, 0, 66, 0, 68, 0, 66, 3, 66, 3, 66, 3], [c, c, c, c, c, c], false, 0.2);
        }
    };
    const flag = (x: number, y: number, z: number, t: Tint): void => {
        m.frame(0, 0, 0, 0);
        m.pole("metal", x, y, z, x, y + 4.2, z, 0.14, iron);
        m.sheet("awning", new Vector3(x, y + 2.9, z), new Vector3(x + 0.01, y + 4.0, z), new Vector3(x + 2.2, y + 3.8, z), new Vector3(x + 2.2, y + 3.0, z), 0.8, t, 0);
    };

    // The ring, clockwise from the west as seen from the village.
    const ring: { x: number; z: number; d: number; h: number; kind: "open" | "cone" | "hoard" }[] = [
        { x: -30, z: 5, d: 9, h: 14, kind: "cone" }, { x: -18, z: 17.5, d: 7, h: 11.5, kind: "open" }, { x: -4.7, z: 23, d: 7.4, h: 15, kind: "open" }, { x: 4.9, z: 23, d: 7.4, h: 15, kind: "open" },
        { x: 18.5, z: 18.5, d: 7, h: 11, kind: "open" }, { x: 30, z: 6, d: 9.6, h: 17.5, kind: "hoard" }, { x: 26, z: -15, d: 8, h: 13, kind: "open" }, { x: 1, z: -25, d: 9, h: 16, kind: "cone" }, { x: -25, z: -15, d: 7.5, h: 12.5, kind: "open" },
    ];
    for (let i = 0; i < ring.length; i++) {
        const a = ring[i], b = ring[(i + 1) % ring.length], gate = i === 2;
        wall(a.x, a.z, b.x, b.z, gate ? 12 : 8.2 + 1.6 * r.next(), 2.4, stone);
        drum(a.x, a.z, a.d, a.h, stone, a.kind);
    }
    // Gate between the two front drums, its bridge up against it.
    m.frame(0.1, 0, 23.1, 0);
    const board: number[] = [], bu: number[] = [], bc: Tint[] = [];
    for (let k = 0; k <= 4; k++) for (let i = 0; i <= 6; i++) {
        const v = k / 4, x = -1.6 + (3.2 * i) / 6;
        board.push(x, 0.2 + v * (k === 4 ? 4.2 + 0.9 * Math.sqrt(Math.max(0, 1 - (x / 1.65) ** 2)) : 4.2), 0.25);
        bu.push((8.1 + 0.8 * (i % 2)) / 16, v * 1.5);
        bc.push(times(wood, 0.55 + 0.25 * (i % 2)));
    }
    plate(m, "oak", 5, 7, board, bu, bc, false, 0.2);
    dark(m, -0.3, 0.3, 7.4, 9.0, 0.3, 1, true);

    // The keep, older and paler than the rest, with clasping turrets and a roof sunk behind its parapet.
    const kx = 3.5, kz = -5, kt = 0.12, kw = 17, kd = 14.5, kh = 27, at = (x: number, z: number): number[] => [kx + x * Math.cos(kt) + z * Math.sin(kt), kz - x * Math.sin(kt) + z * Math.cos(kt)];
    const corner = [[-kw / 2, kd / 2], [kw / 2, kd / 2], [kw / 2, -kd / 2], [-kw / 2, -kd / 2]];
    for (let i = 0; i < 4; i++) {
        const a = at(corner[i][0], corner[i][1]), b = at(corner[(i + 1) % 4][0], corner[(i + 1) % 4][1]);
        wall(a[0], a[1], b[0], b[1], kh, 1.6, old);
        // Turret on each corner, and flat buttresses between.
        const q = at(corner[i][0] * 0.94, corner[i][1] * 0.94), s = 4.6, side = [[-1, 1], [1, 1], [1, -1], [-1, -1]].map((c): number[] => [q[0] + (c[0] * s * Math.cos(kt) + c[1] * s * Math.sin(kt)) / 2, q[1] + (-c[0] * s * Math.sin(kt) + c[1] * s * Math.cos(kt)) / 2]);
        for (let k = 0; k < 4; k++) wall(side[k][0], side[k][1], side[(k + 1) % 4][0], side[(k + 1) % 4][1], kh + 4.2 + (i === 1 ? 2.2 : 0), 1.2, old);
        const len = Math.hypot(b[0] - a[0], b[1] - a[1]);
        m.frame((a[0] + b[0]) / 2, 0, (a[1] + b[1]) / 2, Math.atan2(-(b[1] - a[1]), b[0] - a[0]));
        for (const x of [-len * 0.13, len * 0.13]) m.block("rubble", x, 5, 0.1, 1.5, 41, 0.7, times(old, 0.82), 0, 0, true);
        for (const y of [9, 15.5, 21]) for (const x of [-len * 0.25, 0, len * 0.25]) dark(m, x - 0.42, x + 0.42, y, y + 2.1, 0.16, r.chance(0.55) ? 1 : 0.15, true);
    }
    m.frame(kx, 0, kz, kt);
    roof(kw - 3.4, kd - 3.4, kh - 0.6, kh + 4.6, 3.4, roofs);
    // Hall and chapel inside the ward; their roofs clear the wall.
    m.frame(-14.5, 0, 1.5, 0.35);
    roof(17, 8.6, 8.4, 14.2, 0, times(roofs, 1.35));
    m.frame(17.5, 0, 4.5, -0.6);
    roof(10, 6.4, 8.0, 13.2, 0, times(roofs, 1.15));
    m.frame(-8, 0, -13, 0.1);
    roof(12, 7, 8.2, 12.6, 2.4, times(roofs, 1.25));
    const top = at(corner[1][0] * 0.94, corner[1][1] * 0.94);
    flag(top[0], kh + 6.4, top[1], hex(0x9a2f2a));
    flag(30, 17.5 + 1.9 + 6.6, 6, hex(0x9a2f2a));
    m.frame(0, 0, 0, 0);
    const root = shaded(m, "castle", { radius: 9, samples: 40, ground: false });
    console.log("castle", m.triangles());
    return root;
}

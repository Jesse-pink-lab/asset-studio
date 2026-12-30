// Three-arched packhorse bridge. World coordinates; the deck runs along X.
import { Object3D, Vector3 } from "three";
import { BRIDGE } from "../src/world/layout";
import { bridgeDeck } from "../src/world/height";
import { noise2 } from "../src/world/noise";
import { hex, Model, Tint, vary } from "./lib/kit";
import { Anchor, lantern, marker } from "./lib/house";
import { ashlar, beam, Gap, gap, plate, rubble, shaded, times, voussoirs } from "./lib/build";

type Arch = { x: number; rx: number; ry: number };

export default function bake(): Object3D {
    const m = new Model(41), list: Anchor[] = [];
    const cx = BRIDGE.x, cz = BRIDGE.z, half = BRIDGE.half, side = BRIDGE.width / 2 + 0.22, base = -1.7, spring = 0.12, wall = 0.36;
    const stone = hex(0xa69a85), dressed = hex(0xb2a68f), arches: Arch[] = [{ x: -4.5, rx: 1.68, ry: 1.5 }, { x: 0, rx: 2.12, ry: 2.02 }, { x: 4.5, rx: 1.68, ry: 1.5 }];
    // The deck is even about the middle, so both faces can share one measure along the bridge.
    const deck = (u: number): number => bridgeDeck(cx + u), end = half + 0.6, crest = (u: number): number => deck(u) + (Math.abs(u) < end ? 0.78 : 0.06);
    const gaps: Gap[] = arches.map((a): Gap => { const h = spring + a.ry - base; return gap(a.x, base + h / 2, a.rx * 2, h, true, a.ry); });
    const streaks = (u: number, y: number): Tint => {
        // Rain runs out under the parapet and down from the spouts.
        const k = 0.28 * Math.max(0, noise2(u * 1.6, 7) + 0.3 * noise2(u * 6, 3)) * Math.min(1, Math.max(0, (deck(u) - y) * 2));
        return { r: 1 - k, g: 1 - k * 0.95, b: 1 - k * 1.1 };
    };
    for (const face of [1, -1]) {
        m.frame(cx, 0, cz + face * side, face > 0 ? 0 : Math.PI);
        rubble(m, -half - 1.2, half + 1.2, base, 4.1, 0.02, stone, { gaps, top: crest, shade: streaks, ends: 0.05, dry: -0.3, least: 0.017, relief: 1.25 });
        for (const a of arches) voussoirs(m, a.x, spring, a.rx, a.ry, 0.42, 0.07, 0.6, dressed, a.rx > 2 ? 21 : 17);
        // A flat string course marks the level of the road.
        for (let u = -half - 0.4; u < half + 0.3; u += 0.62) ashlar(m, u + 0.31, deck(u + 0.31) + 0.02, 0.02, 0.63, 0.13, 0.2, dressed, "ftb", { round: 0.025, plain: true, tip: Math.atan((deck(u + 0.41) - deck(u + 0.21)) / 0.2) });
        // Mortar bed that closes the top of the parapet under the coping.
        const bed: number[] = [], bu: number[] = [], bt: Tint[] = [];
        for (const z of [0.02, -wall]) for (let i = 0; i <= 40; i++) {
            const u = -end + (2 * end * i) / 40;
            bed.push(u, deck(u) + 0.8, z);
            bu.push(64 + u, z);
            bt.push(times(stone, 0.8));
        }
        plate(m, "rubble", 2, 41, bed, bu, bt, false, 0.02);
        // Coping, a hand wider than the wall on either side.
        for (let u = -end; u < end - 0.1; u += 0.7) {
            const x = u + 0.35;
            ashlar(m, x, deck(x) + 0.86, -wall / 2 + 0.02, 0.712, 0.18 + m.rng.spread(0.012), 0.52 + m.rng.spread(0.015), dressed, "fktb", { round: 0.045, plain: true, tip: Math.atan((deck(x + 0.1) - deck(x - 0.1)) / 0.2) });
        }
        // Square stones end the parapets.
        for (const e of [-1, 1]) for (let k = 0; k < 4; k++) ashlar(m, e * (end + 0.12), deck(end) - 0.35 + k * 0.36, -wall / 2 + 0.02, 0.5 - 0.06 * (k % 2), 0.35, 0.52, dressed, "fklrt", { round: 0.04 });
        m.frame(cx, 0, cz + face * (side - wall), face > 0 ? Math.PI : 0);
        rubble(m, -end, end, 1.4, 4.1, 0, stone, { bottom: (u) => deck(u) - 0.05, top: (u) => deck(u) + 0.79, ends: 0.05, relief: 0.8, least: 0.015 });
    }
    m.frame(cx, 0, cz, 0);
    // The vaults, their stones laid lengthwise.
    for (const a of arches) {
        const line: number[][] = [], n = 22;
        for (const y of [base, base * 0.5, 0]) line.push([a.x - a.rx, y]);
        for (let i = 0; i <= n; i++) line.push([a.x - Math.cos((i / n) * Math.PI) * a.rx, spring + Math.sin((i / n) * Math.PI) * a.ry]);
        for (const y of [0, base * 0.5, base]) line.push([a.x + a.rx, y]);
        const pos: number[] = [], uv: number[] = [], col: Tint[] = [], across = 10;
        for (let k = 0; k <= across; k++) {
            const z = -side + 0.1 + ((side * 2 - 0.2) * k) / across;
            let run = 0;
            for (let i = 0; i < line.length; i++) {
                if (i > 0) run += Math.hypot(line[i][0] - line[i - 1][0], line[i][1] - line[i - 1][1]);
                pos.push(line[i][0], line[i][1], z);
                uv.push(z + 7, run + a.x);
                col.push(times(stone, 0.78 + 0.12 * noise2(z * 1.3, run)));
            }
        }
        plate(m, "rubble", across + 1, line.length, pos, uv, col, false, 0.03);
    }
    // Cutwaters on the piers part the current; each ends in a sloping cap.
    for (const px of [-2.47, 2.47]) for (const face of [1, -1]) {
        const wide = 0.52, out = 0.86, top = 0.78, long = Math.hypot(wide, out);
        for (const e of [-1, 1]) {
            const nx = (e * out) / long, nz = (face * wide) / long;
            m.frame(cx + px + (e * wide) / 2, 0, cz + face * (side + out / 2), Math.atan2(nx, nz));
            rubble(m, -long / 2, long / 2, base, top, 0, stone, { ends: 0.06, relief: 0.8, dry: -0.3 });
            m.frame(cx + px, 0, cz + face * side, 0);
            const c = times(dressed, 0.8), p = [0, top, face * (out + 0.05), e * (wide + 0.05), top, 0, 0, top + 0.72, 0, 0.0, top + 0.72, 0];
            plate(m, "rubble", 2, 2, p, [64, 0, 65, 0, 64.5, 0.8, 64.5, 0.8], [c, c, c, c], e * face < 0, 0.02);
        }
        m.frame(cx + px, 0, cz + face * (side + out - 0.05), Math.PI / 4);
        for (let k = 0; k < 8; k++) ashlar(m, 0, base + 0.16 + k * 0.31, 0, 0.2 + 0.05 * (k % 2), 0.3, 0.2 + 0.05 * ((k + 1) % 2), dressed, "fklr", { round: 0.05 });
    }
    // The road: earth and gravel trodden between cobbles, crowned, with two ruts.
    const r = m.rng, reach = half + 1.2, edge = side - wall, level = (u: number, z: number): number => deck(u) - (Math.abs(Math.abs(z) - 0.72) < 0.18 ? 0.02 : 0);
    m.frame(cx, 0, cz, 0);
    const pos: number[] = [], uv: number[] = [], col: Tint[] = [], nu = 60, nv = 14;
    for (let i = 0; i <= nv; i++) for (let k = 0; k <= nu; k++) {
        const u = -reach + (2 * reach * k) / nu, z = edge - (2 * edge * i) / nv;
        pos.push(u, level(u, z) - 0.012, z);
        uv.push(u + 950, z + 30);
        col.push({ r: 0.2, g: 0.155, b: 0.11 });
    }
    plate(m, "daub", nv + 1, nu + 1, pos, uv, col, false, 0.02);
    // River cobbles set tight: each fills the cell between its neighbours.
    const b = m.batch("rubble"), P = new Vector3(), N = new Vector3(), long = 88, wide = 13, sx = (2 * reach) / long, sz = (2 * edge) / wide;
    const at = (i: number, k: number): number[] => [-reach + (i + 0.5 + (((k % 2) + 2) % 2) * 0.5 + 0.34 * noise2(i * 1.37 + 0.5, k * 2.71)) * sx, -edge + (k + 0.5 + 0.36 * noise2(i * 2.13 + 7, k * 1.93 + 3)) * sz];
    for (let i = 0; i < long; i++) for (let k = 0; k < wide; k++) {
        const c = at(i, k);
        if (Math.abs(c[0]) > reach - 0.15 || r.chance(0.02)) continue;
        let cell: number[][] = [[-0.3, -0.3], [0.3, -0.3], [0.3, 0.3], [-0.3, 0.3]];
        for (let di = -2; di <= 2; di++) for (let dk = -2; dk <= 2; dk++) {
            if (di === 0 && dk === 0) continue;
            const q = at(i + di, k + dk), nx = q[0] - c[0], nz = q[1] - c[1], l = Math.hypot(nx, nz), lim = l / 2 - 0.009, next: number[][] = [];
            for (let v = 0; v < cell.length; v++) {
                const p = cell[v], w = cell[(v + 1) % cell.length], a = (p[0] * nx + p[1] * nz) / l - lim, e = (w[0] * nx + w[1] * nz) / l - lim;
                if (a <= 0) next.push(p);
                if (a <= 0 !== e <= 0) next.push([p[0] + ((w[0] - p[0]) * a) / (a - e), p[1] + ((w[1] - p[1]) * a) / (a - e)]);
            }
            cell = next;
        }
        // Points along the outline, then a low worn dome.
        const y = level(c[0], c[1]), slope = (deck(c[0] + 0.1) - deck(c[0] - 0.1)) / 0.2, tone = times(vary(r.chance(0.3) ? hex(0x8f8573) : r.chance(0.2) ? hex(0x9c8f86) : stone, r, 0.2), 0.8), u0 = 128 + r.next() * 3, v0 = r.next() * 3, rise = r.range(0.008, 0.02), rings: number[][] = [[], []], n = cell.length;
        for (let q = 0; q < 2; q++) for (let v = 0; v < n; v++) {
            const p = cell[v], g = q === 0 ? 1 : 0.7, x = p[0] * g, z = p[1] * g, l = Math.hypot(p[0], p[1]) + 1e-6;
            P.set(cx + c[0] + x, y + x * slope + (q === 0 ? -0.02 : rise * 0.8), cz + c[1] + z);
            N.set((p[0] / l) * (q === 0 ? 1.1 : 0.35) - slope, 1, (p[1] / l) * (q === 0 ? 1.1 : 0.35)).normalize();
            rings[q].push(b.add(P, N, u0 + x, v0 + z, q === 0 ? times(tone, 0.5) : tone, 0.015));
        }
        P.set(cx + c[0], y + rise, cz + c[1]);
        N.set(-slope, 1, 0).normalize();
        const mid = b.add(P, N, u0, v0, times(tone, 1.06), 0.015);
        for (let v = 0; v < n; v++) {
            const w = (v + 1) % n;
            b.idx.push(rings[0][v], rings[1][v], rings[0][w], rings[0][w], rings[1][v], rings[1][w], rings[1][v], mid, rings[1][w]);
        }
    }
    // Lamp posts at both ends.
    for (const e of [-1, 1]) {
        const x = cx + e * (half + 0.25), y = deck(half) - 0.1, z = cz + side - 0.1;
        m.frame(0, 0, 0, 0);
        beam(m, x, y + 0.2, z, x, y + 2.75, z, 0.15, 0.15, hex(0x7d6c58), 0, 1, 0, { ends: "b" });
        ashlar(m, x, y + 1.02, z + 0.0, 0.42, 0.2, 0.42, dressed, "fklrt", { round: 0.05, plain: true });
        m.frame(x, y, z, 0);
        lantern(m, 0, 2.15, 0.07, list, e < 0 ? "lamp_west" : "lamp_east");
    }
    m.frame(0, 0, 0, 0);
    const root = shaded(m, "bridge", { radius: 2.8, samples: 48, ground: false });
    marker(root, list);
    console.log("bridge", m.triangles());
    return root;
}

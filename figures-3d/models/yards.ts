// Fences, gardens, graves, the jetty, hay and firewood across the rest of the settlement. World coordinates.
import { Object3D, Vector3 } from "three";
import { groundHeight, siteHeight } from "../src/world/height";
import { CHOP, fields, JETTY, MILL, site } from "../src/world/layout";
import { ball, disc, hex, Model } from "./lib/kit";
import { barrel, darkOak, greyOak, oak, paleOak, rubble, strawNew, tuft } from "./lib/house";
import { basket, bench, cabbage, crate, cream, dryWall, haystack, linen, logPile, madder, pot, railFence, sack, tombstone, wattle, weld, woad } from "./lib/props";

export default function bake(): Object3D {
    const m = new Model(131);
    const g = groundHeight, r = m.rng;
    m.frame(0, 0, 0, 0);
    const turned = (cx: number, cz: number, ry: number, x: number, z: number): number[] => [cx + x * Math.cos(ry) + z * Math.sin(ry), cz - x * Math.sin(ry) + z * Math.cos(ry)];

    // Kitchen gardens behind wattle.
    for (const f of fields) {
        if (f.kind !== "cabbage") continue;
        const hw = f.w / 2 + 0.55, hd = f.d / 2 + 0.55;
        const p = (x: number, z: number): number[] => turned(f.x, f.z, f.ry, x, z);
        wattle(m, [p(-0.6, hd), p(-hw, hd), p(-hw, -hd), p(hw, -hd), p(hw, hd), p(0.7, hd)], g);
        // The vegetables come from the factory: src/life/goods.ts.
    }
    // Straw skeps on a shelf by the mill cottage garden.
    const by = g(-40.2, 1.6);
    m.beam("board", -41.4, by + 0.5, 1.6, -38.9, by + 0.5, 1.9, 0.42, 0.05, greyOak, 0, 0, 1);
    for (const x of [-41.2, -39.1]) m.beam("timber", x, by - 0.1, 1.75, x, by + 0.48, 1.75, 0.1, 0.1, oak);

    // Sheep pasture on the west slope, lanes and paddocks.
    railFence(m, [[-33, 21], [-34.5, 31], [-37, 42], [-44, 56], [-58, 62], [-74, 54], [-80, 40], [-78, 24]], g);
    railFence(m, [[-33, 21], [-36, 13.5], [-41.5, 11.2]], g);
    railFence(m, [[36.5, 27.8], [48, 39.8], [57, 45.5], [57.5, 36], [51, 27], [46.5, 21.5]], g);
    railFence(m, [[46.5, 21.5], [38.5, 22.2], [36.5, 27.8]], g);
    railFence(m, [[52, -11], [64, -9.5], [80, -9.4]], g);
    railFence(m, [[-24, 20], [-25.5, 32], [-27, 40]], g);

    // Churchyard.
    const c = site("chapel");
    const wall: number[][] = [];
    for (let i = 0; i <= 22; i++) {
        const a = 1.72 + (i / 22) * (Math.PI * 2 - 0.42);
        wall.push([c.x - 1 + Math.cos(a) * 15.5, c.z + 0.5 + Math.sin(a) * 11.2]);
    }
    dryWall(m, wall, g, 0.72, rubble);
    for (let i = 0; i < 26; i++) {
        const a = r.next() * 6.283, x = c.x + 2 + Math.cos(a) * r.range(8.4, 13), z = c.z + 1 + Math.sin(a) * r.range(5.4, 9);
        if (Math.abs(z - c.z) < 5.4 && Math.abs(x - c.x) < 9) continue;
        if (Math.hypot(x - 35.6, z + 62.5) < 2.2) continue;
        tombstone(m, x, g(x, z), z, 0.1 + r.spread(0.25), r.int(3));
    }
    // Lych gate.
    const lx = 35.5, lz = -60.3, ly = g(lx, lz);
    m.frame(lx, ly, lz, 0.2);
    for (const e of [-1, 1]) {
        for (const f of [-1, 1]) m.beam("timber", e * 1.15, -0.2, f * 0.6, e * 1.15, 2.3, f * 0.6, 0.18, 0.18, darkOak);
        m.beam("timber", e * 1.15, 2.3, -0.95, e * 1.15, 2.3, 0.95, 0.18, 0.18, darkOak, 1, 0);
        m.beam("timber", -1.5, 2.36, e * 0.8, 1.5, 2.36, e * 0.8, 0.14, 0.14, darkOak);
        for (let j = 0; j < 7; j++) for (let i = 0; i < 13; i++) m.block("shingle", -1.55 + i * 0.26, 2.42 + j * 0.145, e * (1.12 - j * 0.155), 0.25, 0.05, 0.34, hex(0x6d5a48), 0, 0);
    }
    m.frame(0, 0, 0, 0);

    // Jetty.
    m.frame(JETTY.x, JETTY.y, JETTY.z, JETTY.ry);
    for (let i = 0; i < 21; i++) m.beam("board", -0.9 + i * 0.29, -0.05, -JETTY.width / 2 - r.next() * 0.05, -0.9 + i * 0.29, -0.05, JETTY.width / 2 + r.next() * 0.05, 0.27, 0.05, greyOak, 0, 0, 1);
    for (const e of [-1, 1]) m.beam("timber", -1.2, -0.17, e * 0.5, JETTY.length, -0.17, e * 0.5, 0.16, 0.16, oak);
    for (const x of [0.6, 2.7, 4.9]) for (const e of [-1, 1]) m.pole("timber", x, -2.6, e * 0.68, x + r.spread(0.04), x > 4 ? 0.75 : 0.2, e * 0.68, 0.17, darkOak);
    basket(m, 1.2, -0.02, 0.4, 0.5, 0.34, "none");
    barrel(m, 0.2, -0.02, -0.42, 0.5, 0.66, oak);
    // A line made fast round the end post: five close turns, a hitch across them and its tail hanging down.
    {
        const hemp = hex(0x9b8357), n = 18, turns = 5, at = (i: number): [number, number, number] => { const q = (i / n) * Math.PI * 2, k = Math.max(Math.abs(Math.cos(q)), Math.abs(Math.sin(q))), rr = 0.094 + 0.012 * (1 - k); return [4.9 + Math.cos(q) * rr, 0.36 + (i / n) * 0.0215 + 0.0025 * Math.sin(i * 1.3), 0.68 + Math.sin(q) * rr]; };
        for (let i = 0; i < n * turns; i++) { const p = at(i), q = at(i + 1.08); m.pole("cloth", p[0], p[1], p[2], q[0], q[1], q[2], 0.021, hemp); }
        const tail: [number, number, number][] = [[4.99, 0.465, 0.645], [5.012, 0.42, 0.655], [5.012, 0.35, 0.668], [5.006, 0.27, 0.674], [5.004, 0.17, 0.668], [5.008, 0.09, 0.672]];
        for (let i = 0; i < tail.length - 1; i++) m.pole("cloth", ...tail[i], ...tail[i + 1], 0.021, hemp);
        m.pole("cloth", 5.008, 0.10, 0.672, 5.012, 0.045, 0.674, 0.032, hemp);
    }
    m.frame(0, 0, 0, 0);

    // Mill yard: sacks waiting, worn-out stones, the woodcutter's corner.
    const my = (x: number, z: number): number => g(x, z);
    for (let i = 0; i < 3; i++) m.aim("stone", disc[0], MILL.x - 5.45 - i * 0.05, my(-23, -3) + 0.66, -2.9 - i * 0.34, 0.95, 0.24, 0, 0, 0, 1, 1.36, 0.2, 1.36, hex(0xa8a294));
    logPile(m, -31.6, my(-31.6, -4.6), -4.6, 0.42, 2.8, 7);
    logPile(m, CHOP.x - 1.2, my(CHOP.x - 1.2, 1.4), 1.4, 1.4, 1.9, 5);
    m.place("timber", disc[0], CHOP.x, my(CHOP.x, CHOP.z) - 0.05, CHOP.z, 0.62, 0.55, 0.62, hex(0x7a6248));
    for (let i = 0; i < 20; i++) m.block("board", CHOP.x + r.spread(1.1), my(CHOP.x, CHOP.z) + 0.06, CHOP.z + r.spread(1.0), 0.09, 0.09, 0.36, hex(0xc09a68), r.next() * 6, r.spread(0.3));

    // Hay and firewood round the farm.
    logPile(m, 28.6, g(28.6, 19.6), 19.6, 0.32, 2.2, 6);
    logPile(m, 45.2, g(45.2, -8.2), -8.2, -1.5, 2.4, 6);
    logPile(m, 9.7, g(9.7, -43.2), -43.2, 0.2, 2.2, 6);
    // Trough and pens beside the barn.
    railFence(m, [[63, 1.5], [70, -0.5], [74, 6], [66.5, 9.5]], g, 3);
    const ty = g(64.8, 4.2);
    m.beam("board", 63.6, ty + 0.36, 4.6, 66, ty + 0.36, 3.8, 0.5, 0.06, greyOak, 0, 0, 1);
    for (const e of [-0.22, 0.22]) m.beam("board", 63.6 + e * 0.3, ty + 0.5, 4.6 + e, 66 + e * 0.3, ty + 0.5, 3.8 + e, 0.3, 0.05, greyOak, 0.3, 1);

    // Doorstep life.
    const step = (id: string, x: number, z: number, f: (x: number, y: number, z: number, ry: number) => void): void => {
        const q = site(id), p = turned(q.x, q.z, q.ry, x, z);
        f(p[0], Math.max(g(p[0], p[1]), siteHeight(id) - 0.4), p[1], q.ry);
    };
    step("cottageE", -2.9, 3.6, (x, y, z, ry) => bench(m, x, y, z, 1.5, ry));
    step("cottageD", 2.6, 3.4, (x, y, z, ry) => bench(m, x, y, z, 1.4, ry));
    step("houseB", 2.7, 3.7, (x, y, z, ry) => bench(m, x, y, z, 1.6, ry));
    step("houseC", -2.7, 3.7, (x, y, z) => crate(m, x + 0.9, y, z + 0.2, 0.7, 0.42, 0.5, 0.4));
    step("millcottage", 2.4, 3.5, (x, y, z, ry) => bench(m, x, y, z, 1.5, ry));
    // Climbing roses on a few walls.
    const climbers: { id: string; x: number; z: number; turn: number }[] = [
        { id: "cottageE", x: 4.02, z: 1.2, turn: 1.57 }, { id: "millcottage", x: -0.2, z: 2.86, turn: 0 }, { id: "cottageD", x: 3.8, z: 0.8, turn: 1.57 }, { id: "houseB", x: -4.45, z: 0.8, turn: -1.57 },
    ];
    for (const q of climbers) {
        const s0 = site(q.id), p = turned(s0.x, s0.z, s0.ry, q.x, q.z);
        m.frame(p[0], siteHeight(q.id), p[1], s0.ry + q.turn);
        for (let i = 0; i < 9; i++) {
            const u = i / 9, x = Math.sin(i * 1.9) * 0.5 * u;
            tuft(m, x, 0.15 + u * (q.id === "millcottage" ? 1.45 : 2.7), 0.1, 0.9 * (0.5 + u * 0.7), 0.5, 0.2, 46, 9, hex(i % 2 === 0 ? 0xc45a68 : 0xd98a94));
        }
        m.frame(0, 0, 0, 0);
    }

    // Washing between cottage D and the riverside willow.
    const w0 = [18.9, 6.6], w1 = [21.6, 11.4], a0 = g(w0[0], w0[1]), a1 = g(w1[0], w1[1]);
    m.beam("timber", w0[0], a0 - 0.2, w0[1], w0[0], a0 + 2.1, w0[1], 0.09, 0.09, paleOak);
    m.beam("timber", w1[0], a1 - 0.2, w1[1], w1[0], a1 + 2.1, w1[1], 0.09, 0.09, paleOak);
    m.pole("cloth", w0[0], a0 + 2.02, w0[1], w1[0], a1 + 2.02, w1[1], 0.014, linen);
    const wash = [cream, linen, woad, cream, madder, linen, weld];
    const batch = m.batch("flag"), len = Math.hypot(w1[0] - w0[0], w1[1] - w0[1]), dx = (w1[0] - w0[0]) / len, dz = (w1[1] - w0[1]) / len;
    let u = 0.35;
    for (let i = 0; i < wash.length; i++) {
        const wide = 0.42 + 0.22 * (i % 3), drop = 0.7 + 0.22 * ((i * 2) % 3), t = wash[i], b = batch.pos.length / 3;
        for (let k = 0; k <= 6; k++) for (let e = 0; e <= 4; e++) {
            const q = u + (e / 4) * wide, v = k / 6;
            batch.pos.push(w0[0] + dx * q, a0 + (a1 - a0) * (q / len) + 2.01 - 0.03 * Math.sin((q / len) * Math.PI) - v * drop, w0[1] + dz * q);
            batch.nor.push(-dz, 0, dx);
            batch.uv.push(q, v * 0.85);
            batch.col.push(t.r, t.g, t.b, 1);
        }
        for (let k = 0; k < 6; k++) for (let e = 0; e < 4; e++) {
            const p = b + k * 5 + e;
            batch.idx.push(p, p + 5, p + 1, p + 1, p + 5, p + 6);
        }
        u += wide + 0.14;
    }
    basket(m, 19.4, g(19.4, 9.2), 9.2, 0.62, 0.34, "none");

    // Signpost where the roads part.
    const px = -28.8, pz = 17.5, py = g(px, pz);
    m.beam("timber", px, py - 0.3, pz, px, py + 2.3, pz, 0.14, 0.14, oak);
    for (const q of [[0.2, 1.95, 0.6], [2.6, 1.68, 0.5]]) m.beam("board", px, py + q[1], pz, px + Math.cos(q[0]) * 0.95, py + q[1] + 0.02, pz - Math.sin(q[0]) * 0.95, 0.2, 0.035, paleOak, Math.sin(q[0]), Math.cos(q[0]));
    const root = m.finish("yards", { radius: 1.2, samples: 20, ground: false });
    console.log("yards", m.triangles());
    return root;
}

// Moving parts of the mill, each a named group turning about its own origin.
import { SACKS } from "./lib/sacks";
import { Group, Object3D } from "three";
import * as s from "clay/modeling";
import { WHEEL } from "../src/world/layout";
import { cleanBlocks, disc, hex, Model, rod, Shape, shapeOf } from "./lib/kit";
import { darkOak, greyOak, iron, oak, paleOak } from "./lib/house";

const wetOak = hex(0x4a3b2c);

function named(m: Model, name: string, radius: number): Group {
    const g = m.finish(name, { radius, samples: 40, ground: false });
    g.name = name;
    return g;
}

/** Turns about Z. The top travels toward +X, so the buckets fill on that side. */
function wheel(): Group {
    const m = new Model(5);
    const R = WHEEL.radius, W = WHEEL.width, inner = R - 0.4, mid = R - 0.21, n = WHEEL.buckets;
    const seg = 48;
    for (let i = 0; i < seg; i++) {
        const a = (i / seg) * Math.PI * 2, b = ((i + 1.06) / seg) * Math.PI * 2;
        for (const z of [-W / 2, W / 2]) {
            // Shrouds: two layers of felloes on each side.
            const r0 = R - 0.19;
            m.beam("timber", Math.cos(a) * r0, Math.sin(a) * r0, z, Math.cos(b) * r0, Math.sin(b) * r0, z, 0.42, 0.075, wetOak);
            m.beam("timber", Math.cos(a) * (inner - 0.05), Math.sin(a) * (inner - 0.05), z * 1.03, Math.cos(b) * (inner - 0.05), Math.sin(b) * (inner - 0.05), z * 1.03, 0.16, 0.11, darkOak);
        }
        const c = (a + b) / 2;
        m.beam("board", Math.cos(c) * inner, Math.sin(c) * inner, -W / 2, Math.cos(c) * inner, Math.sin(c) * inner, W / 2, 0.29, 0.03, wetOak, Math.cos(c), 0, Math.sin(c));
    }
    for (let i = 0; i < n; i++) {
        const a = (i / n) * Math.PI * 2, back = a + (Math.PI * 2 / n) * 0.72;
        const mx = Math.cos(a), my = Math.sin(a);
        // Riser, then the slanted board that keeps the water in.
        m.aim("board", cleanBlocks[0], mx * (inner + mid) * 0.5, my * (inner + mid) * 0.5, 0, 0, 0, 1, -my, mx, 0, mid - inner + 0.03, W * 0.97, 0.03, wetOak);
        const ox = Math.cos(back) * (R + 0.005), oy = Math.sin(back) * (R + 0.005), px = mx * mid, py = my * mid;
        const dx = ox - px, dy = oy - py, l = Math.hypot(dx, dy);
        m.aim("board", cleanBlocks[1], (px + ox) / 2, (py + oy) / 2, 0, 0, 0, 1, -dy / l, dx / l, 0, l + 0.02, W * 0.97, 0.028, wetOak);
    }
    for (const z of [-W * 0.42, W * 0.42]) {
        for (let i = 0; i < 8; i++) {
            const a = (i / 8) * Math.PI * 2 + 0.2;
            m.beam("timber", Math.cos(a) * 0.2, Math.sin(a) * 0.2, z, Math.cos(a) * (inner + 0.02), Math.sin(a) * (inner + 0.02), z, 0.17, 0.12, oak);
        }
        for (let i = 0; i < 12; i++) {
            const a = (i / 12) * Math.PI * 2, b = ((i + 1.08) / 12) * Math.PI * 2;
            m.beam("timber", Math.cos(a) * 0.42, Math.sin(a) * 0.42, z, Math.cos(b) * 0.42, Math.sin(b) * 0.42, z, 0.2, 0.17, oak);
        }
    }
    // Axle from beyond the wheel back into the gear room.
    const zIn = -WHEEL.z + 1.05, zOut = 1.05;
    m.aim("timber", rod[0], 0, 0, zIn, 0, 0, 1, 0, 1, 0, 0.46, zOut - zIn, 0.46, oak);
    for (const z of [-0.95, -0.75, 0.72, 0.95, zIn + 0.3, zIn + 1.4]) m.aim("metal", disc[0], 0, 0, z, 0, 0, 1, 0, 1, 0, 0.485, 0.07, 0.485, iron);
    // Pit wheel: face cogs point along -Z.
    const gz = zIn + 0.62, gr = 1.12;
    for (let i = 0; i < 28; i++) {
        const a = (i / 28) * Math.PI * 2, b = ((i + 1.06) / 28) * Math.PI * 2;
        m.beam("timber", Math.cos(a) * (gr - 0.1), Math.sin(a) * (gr - 0.1), gz, Math.cos(b) * (gr - 0.1), Math.sin(b) * (gr - 0.1), gz, 0.24, 0.15, oak);
    }
    for (let i = 0; i < 40; i++) {
        const a = ((i + 0.5) / 40) * Math.PI * 2;
        m.aim("board", cleanBlocks[2], Math.cos(a) * (gr - 0.08), Math.sin(a) * (gr - 0.08), gz - 0.14, 0, 0, 1, Math.cos(a), Math.sin(a), 0, 0.075, 0.17, 0.13, paleOak);
    }
    for (let i = 0; i < 6; i++) {
        const a = (i / 6) * Math.PI * 2;
        m.beam("timber", Math.cos(a) * 0.18, Math.sin(a) * 0.18, gz, Math.cos(a) * (gr - 0.14), Math.sin(a) * (gr - 0.14), gz, 0.15, 0.13, oak);
    }
    return named(m, "wheel", 1.2);
}

/** Upright shaft with the wallower at the foot and the great spur wheel above. Turns about Y. */
function shaft(): Group {
    const m = new Model(6);
    m.pole("timber", 0, -0.35, 0, 0, 2.2, 0, 0.3, oak);
    for (const y of [-0.14, 0.2]) {
        m.place("timber", disc[0], 0, y, 0, 0.78, 0.075, 0.78, oak);
        m.place("metal", disc[0], 0, y + 0.02, 0, 0.8, 0.035, 0.8, iron);
    }
    for (let i = 0; i < 12; i++) {
        const a = (i / 12) * Math.PI * 2;
        m.pole("board", Math.cos(a) * 0.31, -0.12, Math.sin(a) * 0.31, Math.cos(a) * 0.31, 0.24, Math.sin(a) * 0.31, 0.075, paleOak);
    }
    const y = 0.72, gr = 1.02;
    for (let i = 0; i < 28; i++) {
        const a = (i / 28) * Math.PI * 2, b = ((i + 1.06) / 28) * Math.PI * 2;
        m.beam("timber", Math.cos(a) * (gr - 0.1), y, Math.sin(a) * (gr - 0.1), Math.cos(b) * (gr - 0.1), y, Math.sin(b) * (gr - 0.1), 0.2, 0.15, oak, 0, 0, 1);
    }
    for (let i = 0; i < 48; i++) {
        const a = ((i + 0.5) / 48) * Math.PI * 2;
        m.aim("board", cleanBlocks[3], Math.cos(a) * (gr + 0.05), y, Math.sin(a) * (gr + 0.05), Math.cos(a), 0, Math.sin(a), 0, 1, 0, 0.07, 0.16, 0.12, paleOak);
    }
    for (let i = 0; i < 6; i++) {
        const a = (i / 6) * Math.PI * 2 + 0.3;
        m.beam("timber", Math.cos(a) * 0.12, y, Math.sin(a) * 0.12, Math.cos(a) * (gr - 0.12), y, Math.sin(a) * (gr - 0.12), 0.14, 0.13, oak, 0, 0, 1);
    }
    return named(m, "shaft", 0.8);
}

/** Stone nut, spindle and the running millstone. Turns about Y. */
function runner(): Group {
    const m = new Model(7);
    m.pole("metal", 0, 0.1, 0, 0, 1.36, 0, 0.07, iron);
    for (const y of [-0.12, 0.12]) m.place("timber", disc[0], 0, y + 1.03, 0, 0.62, 0.06, 0.62, oak);
    for (let i = 0; i < 10; i++) {
        const a = (i / 10) * Math.PI * 2;
        m.pole("board", Math.cos(a) * 0.25, 0.92, Math.sin(a) * 0.25, Math.cos(a) * 0.25, 1.18, Math.sin(a) * 0.25, 0.065, paleOak);
    }
    const made: Shape[] = [];
    s.detail(36, () => {
        const st = s.tube("stone", 1.42, 0.26, 0.24);
        s.fillet(st, 0.03);
        made.push(shapeOf(st));
    });
    m.place("stone", made[0], 0, 0, 0, 1, 1, 1, hex(0xb5ae9e));
    // Dressed furrows make the turning visible.
    for (let i = 0; i < 9; i++) {
        const a = (i / 9) * Math.PI * 2;
        m.beam("stone", Math.cos(a) * 0.17, 0.245, Math.sin(a) * 0.17, Math.cos(a + 0.35) * 0.66, 0.245, Math.sin(a + 0.35) * 0.66, 0.035, 0.012, hex(0x5d574c), 0, 0, 1);
    }
    m.place("metal", disc[0], 0, 0.2, 0, 0.3, 0.05, 0.3, iron);
    return named(m, "runner", 0.8);
}

/** Two-wheel hoist sack and a spare tub for the well. */
function sack(): Group {
    const m = new Model(8);
    m.place("sack", SACKS[1], 0, -0.86, 0, 0.5, 0.8, 0.5, hex(0xc3b08a));
    m.place("timber", disc[0], 0, -0.14, 0, 0.15, 0.03, 0.15, greyOak);
    return named(m, "sack", 0.4);
}

export default function bake(): Object3D {
    const root = new Group();
    root.add(wheel(), shaft(), runner(), sack());
    return root;
}

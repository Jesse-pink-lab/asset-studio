// Walls and what is set into them: frames with daubed panels, log and clay walls, windows, doors, and the odds and ends that lean on a house.
// Wall helpers work in a wall frame: X runs along the wall, Y up and Z outdoors. The face of a timber wall is z = 0.
import { clamp, noise2, smooth } from "../../src/world/noise";
import { ball, disc, hex, Model, Tint, vary } from "./kit";
import { ashlar, beam, board, crook, cut, Daub, daub, dye, Gap, gap, hewn, lines, log, mixTint, pegs, plate, quoins, rubble, surround, times } from "./build";

const rgb = (r: number, g: number, b: number): Tint => ({ r, g, b });
export const iron = hex(0x3d3021);

// ---- Openings ----------------------------------------------------------------------------------------------------------

/** The dark of a room behind an opening, with firelight in it after dark. `glow` 0 to 1; `glass` draws leaded panes instead. */
export function dark(m: Model, x0: number, x1: number, y0: number, y1: number, z: number, glow: number, glass = false): void {
    const c = rgb(m.rng.next(), glow, glass ? 0 : 1), uv = glass ? [x0, y0, x1, y0, x0, y1, x1, y1] : [x0, y0, x1, y0, x0, y1, x1, y1];
    plate(m, "glass", 2, 2, [x0, y0, z, x1, y0, z, x0, y1, z, x1, y1, z], uv, [c, c, c, c], false, 0.05);
}

export type Window = {
    /** Upright oak bars, set corner-on. Leave out for none. */
    bars?: number; glow?: number; glass?: boolean; mullions?: number; transom?: boolean;
    /** Board shutters: "side" folds back on the wall (one leaf, or two when wide), "top" is propped open on a stick, "shut" closes half of it. */
    shutter?: "side" | "pair" | "top" | "half"; leaf?: Tint; hood?: boolean; sill?: boolean;
};

/** A framed opening with its middle at (x, y). The frame's face stands at z = `z`. */
export function window(m: Model, x: number, y: number, w: number, h: number, z: number, t: Tint, o: Window = {}): void {
    const r = m.rng, x0 = x - w / 2, x1 = x + w / 2, y0 = y - h / 2, y1 = y + h / 2, f = 0.09, deep = 0.17, leaf = o.leaf ?? hex(0x8a7a66);
    dark(m, x0 - 0.02, x1 + 0.02, y0 - 0.02, y1 + 0.02, z - 0.12, o.glow ?? (r.chance(0.7) ? r.range(0.4, 1) : 0.12), o.glass ?? false);
    for (const e of [x0 - f / 2, x1 + f / 2]) beam(m, e, y0 - 0.02, z - deep / 2, e, y1 + 0.02, z - deep / 2, f, deep, t, 0, 1, 0, { ends: "", step: 2 });
    beam(m, x0 - f - 0.05, y1 + f / 2, z - deep / 2 + 0.012, x1 + f + 0.05, y1 + f / 2, z - deep / 2 + 0.012, f * 1.1, deep, t, 0, 1, 0, { step: 2 });
    beam(m, x0 - f - 0.05, y0 - f * 0.4, z - deep / 2 + 0.035, x1 + f + 0.05, y0 - f * 0.4, z - deep / 2 + 0.035, f * 0.8, deep + 0.03, t, 0, 1, 0, { step: 2 });
    for (let i = 1; i <= (o.mullions ?? 0); i++) {
        const q = x0 + (w * i) / ((o.mullions ?? 0) + 1);
        beam(m, q, y0, z - 0.075, q, y1, z - 0.075, 0.06, 0.09, t, 0, 1, 0, { ends: "", step: 2 });
    }
    if (o.transom === true) beam(m, x0, y0 + h * 0.63, z - 0.07, x1, y0 + h * 0.63, z - 0.07, 0.055, 0.085, t, 0, 1, 0, { ends: "", step: 2 });
    const bars = o.bars ?? 0;
    for (let i = 0; i < bars; i++) {
        const q = x0 + (w * (i + 0.5)) / bars + r.spread(0.006);
        beam(m, q, y0 - 0.01, z - 0.045, q, y1 + 0.01, z - 0.045, 0.036, 0.036, times(t, 1.15), 0.7, 0.7, 0, { ends: "", step: 2, wane: 0.003 });
    }
    const shade = (v: number): number => 0.82 + 0.25 * v;
    if (o.shutter === "side" || o.shutter === "pair") {
        const each = o.shutter === "pair" ? [-1, 1] : [r.chance(0.5) ? -1 : 1], lw = o.shutter === "pair" ? w * 0.52 : w * 0.98;
        for (const e of each) {
            const hinge = e < 0 ? x0 - f - 0.012 : x1 + f + 0.012, n = Math.max(2, Math.round(lw / 0.15)), ajar = r.range(0.015, 0.05);
            for (let i = 0; i < n; i++) {
                const q = hinge + e * lw * ((i + 0.5) / n), out = z + 0.022 + ajar * ((i + 0.5) / n);
                board(m, q, y0 - 0.03 + r.spread(0.006), out, q, y1 + 0.03 + r.spread(0.006), out, lw / n - 0.004, 0.024, leaf, e * -0.05, 1, 0, { tone: shade });
            }
            for (const v of [0.17, 0.83]) board(m, hinge + e * 0.02, y0 + h * v, z + 0.046, hinge + e * lw * 0.96, y0 + h * v + r.spread(0.008), z + 0.046 + ajar, 0.07, 0.022, leaf, 0, 1);
        }
    } else if (o.shutter === "top") {
        const n = Math.max(3, Math.round(w / 0.15)), lean = 0.86, len = h * 1.02;
        for (let i = 0; i < n; i++) {
            const q = x0 + (w * (i + 0.5)) / n;
            board(m, q, y1 + 0.03, z + 0.03, q, y1 + 0.03 - Math.cos(lean) * len * 0.62, z + 0.03 + Math.sin(lean) * len, w / n - 0.004, 0.022, leaf, 0, Math.cos(lean), Math.sin(lean));
        }
        log(m, [x + w * 0.2, y0 + 0.02, z + 0.03, x + w * 0.24, y1 + 0.02 - Math.cos(lean) * len * 0.56, z + 0.03 + Math.sin(lean) * len * 0.9], 0.026, leaf, { sides: 5 });
    } else if (o.shutter === "half") {
        const n = Math.max(2, Math.round((w * 0.5) / 0.14));
        for (let i = 0; i < n; i++) {
            const q = x0 + (w * 0.5 * (i + 0.5)) / n;
            board(m, q, y0, z - 0.02, q, y1, z - 0.02, (w * 0.5) / n - 0.004, 0.022, leaf, 0, 1, 0, { tone: shade });
        }
        board(m, x0 + 0.01, y + h * 0.27, z + 0.002, x0 + w * 0.49, y + h * 0.27, z + 0.002, 0.06, 0.02, leaf);
    }
    if (o.hood === true) {
        // A plank to throw the rain clear.
        board(m, x0 - 0.2, y1 + 0.17, z + 0.07, x1 + 0.2, y1 + 0.17, z + 0.07, 0.24, 0.024, times(t, 0.95), 0, 0.42, 0.9);
        for (const e of [x0 - 0.1, x1 + 0.1]) beam(m, e, y1 + 0.02, z + 0.005, e, y1 + 0.14, z + 0.13, 0.035, 0.04, t, 1, 0, 0, { step: 2 });
    }
}

export type Door = {
    leaf?: Tint; straps?: boolean; /** "hatch" leaves the upper half open on the dark inside. */ leafs?: "shut" | "hatch" | "open"; arch?: boolean; step?: Tint; stepWide?: number; glow?: number; low?: number; bar?: boolean; frame?: boolean;
};

/** Plank door standing in its frame, threshold at y0. The frame's face stands at z = `z`. */
export function door(m: Model, x: number, y0: number, w: number, h: number, z: number, t: Tint, o: Door = {}): void {
    const r = m.rng, leaf = o.leaf ?? hex(0x86745f), n = Math.max(3, Math.round(w / 0.24)), back = z - 0.075, kind = o.leafs ?? "shut", f = 0.15;
    dark(m, x - w / 2 - 0.1, x + w / 2 + 0.1, y0 - 0.06, y0 + h + 0.13, z - 0.16, o.glow ?? 0.3);
    const cuts: number[] = [0];
    for (let i = 1; i < n; i++) cuts.push((i + r.spread(0.22)) / n);
    cuts.push(1);
    // Feet scuff and rain splashes the foot of the boards; hands polish the latch side.
    const worn = (v: number): number => (0.66 + 0.36 * smooth(0, 0.22, v)) * (1 + 0.12 * smooth(0.18, 0, Math.abs(v - 0.55)));
    const planks = (ya: number, yb: number): void => {
        for (let i = 0; i < n; i++) {
            const a = x - w / 2 + w * cuts[i], b = x - w / 2 + w * cuts[i + 1], q = (a + b) / 2;
            board(m, q, ya + 0.012 + r.next() * 0.012, back + r.spread(0.004), q, yb - 0.008, back + r.spread(0.004), b - a - 0.005, 0.036, vary(leaf, r, 0.1), 0, 1, 0, { tone: worn, step: 0.5 });
        }
    };
    const fit = (ya: number, yb: number, at: number[]): void => {
        for (const v of at) {
            const y = ya + (yb - ya) * v;
            if (o.straps !== false) {
                // Smith's work: a tapering strap, nailed, turned over at its tip.
                m.beam("metal", x - w / 2 + 0.005, y, back + 0.024, x + w * 0.3, y + r.spread(0.006), back + 0.024, 0.046, 0.009, iron);
                m.beam("metal", x + w * 0.29, y, back + 0.024, x + w * 0.36, y + 0.035, back + 0.026, 0.026, 0.009, iron);
                m.beam("metal", x + w * 0.29, y, back + 0.024, x + w * 0.36, y - 0.035, back + 0.026, 0.026, 0.009, iron);
                for (let k = 0; k < 4; k++) m.place("metal", ball[0], x - w / 2 + 0.07 + k * w * 0.19, y - 0.01, back + 0.026, 0.021, 0.021, 0.016, iron);
            } else board(m, x - w / 2 + 0.02, y, back + 0.03, x + w / 2 - 0.02, y + r.spread(0.01), back + 0.03, 0.11, 0.026, leaf);
        }
    };
    if (kind === "shut") {
        planks(y0, y0 + h);
        fit(y0, y0 + h, [0.17, 0.8]);
    } else if (kind === "hatch") {
        planks(y0, y0 + h * 0.52);
        fit(y0, y0 + h * 0.52, [0.24, 0.8]);
        board(m, x - w / 2, y0 + h * 0.525, back + 0.012, x + w / 2, y0 + h * 0.525, back + 0.012, 0.05, 0.07, leaf);
    }
    if (kind !== "open") {
        const y = y0 + (kind === "hatch" ? h * 0.4 : h * 0.5);
        if (o.straps !== false) {
            m.place("metal", ball[0], x + w * 0.4, y - 0.02, back + 0.022, 0.05, 0.05, 0.018, iron);
            for (let k = 0; k < 7; k++) {
                const a = (k / 7) * Math.PI * 2, c = ((k + 1.1) / 7) * Math.PI * 2;
                m.beam("metal", x + w * 0.4 + Math.cos(a) * 0.034, y - 0.035 + Math.sin(a) * 0.034, back + 0.036, x + w * 0.4 + Math.cos(c) * 0.034, y - 0.035 + Math.sin(c) * 0.034, back + 0.036, 0.009, 0.009, iron);
            }
        } else beam(m, x + w * 0.24, y, back + 0.035, x + w * 0.5, y, back + 0.035, 0.05, 0.035, leaf);
    }
    if (o.frame !== false) {
        for (const e of [-1, 1]) beam(m, x + e * (w / 2 + f / 2), y0 - 0.02, z - 0.09, x + e * (w / 2 + f / 2), y0 + h + 0.02, z - 0.09, f, 0.2, t, 0, 1, 0, { ends: "" });
        beam(m, x - w / 2 - f - 0.09, y0 + h + 0.085, z - 0.085, x + w / 2 + f + 0.09, y0 + h + 0.085, z - 0.085, 0.18, 0.21, t);
        for (const e of [-1, 1]) pegs(m, x + e * (w / 2 + f / 2), y0 + h + 0.085, z + 0.02, 0, 0.035, t);
        if (o.arch === true) for (const e of [-1, 1]) crook(m, x + e * (w / 2 + 0.01), y0 + h - 0.4, x + e * 0.03, y0 + h + 0.0, z - 0.06, e * 0.1, 0.15, 0.13, t, { ends: "" });
    }
    if (o.step !== undefined) threshold(m, x, y0, o.stepWide ?? w + 0.4, z, o.step, o.low ?? 0.3);
}

/** A doorstep hollowed by feet, on a lower one if the ground is far down. `y` is its top, `low` how far down the ground lies. */
export function threshold(m: Model, x: number, y: number, w: number, z: number, t: Tint, low: number): void {
    const r = m.rng, slab = (top: number, wide: number, z0: number, deep: number): void => {
        cut(m, wide, 0.17, deep, 0.035, vary(t, r, 0.1), "ftlr", true, (a, b, c, out) => out.set(x + a, top - 0.085 + b - (b > 0 ? 0.028 * Math.exp(-a * a * 9) * smooth(-0.5, 0.3, c / deep) : 0), z0 + c));
    };
    slab(y, w, z + 0.12, 0.52);
    if (low > 0.24) slab(y - 0.17, w * r.range(1.12, 1.25), z + 0.42, 0.56);
    if (low > 0.45) slab(y - 0.34, w * r.range(1.2, 1.35), z + 0.74, 0.56);
}

// ---- Framed walls ------------------------------------------------------------------------------------------------------

export type Opening = { kind: "window" | "door"; bay: number; y: number; w: number; h: number; window: Window | undefined; door: Door | undefined };
/** A window in one bay with its middle at height y. */
export function light(bay: number, y: number, w: number, h: number, o: Window = {}): Opening { return { kind: "window", bay, y, w, h, window: o, door: undefined }; }
/** A door in one bay with its threshold at height y. */
export function entry(bay: number, y: number, w: number, h: number, o: Door = {}): Opening { return { kind: "door", bay, y, w, h, window: undefined, door: o }; }
/** A brace in one bay: it leans from the foot of one upright to the head of the other. `lean` 1 rises to the right; `bow` bends it. */
export type Brace = { bay: number; lean: number; bow: number; from?: number; to?: number };
export type Framing = {
    x0: number; x1: number; y0: number; y1: number; uprights: number[]; /** Heights of the rails. */ rails: number[]; timber: Tint; clay: Tint;
    worn?: number; foot?: number; braces?: Brace[]; sets?: Opening[]; corner?: number; stud?: number; shade?: (x: number, y: number) => Tint; top?: (x: number) => number;
    /** Panels by bay and row: broken open on the wattle, or daubed anew and not yet limed. */
    broken?: number[][]; mended?: number[][]; sill?: boolean; head?: boolean; pins?: boolean; washed?: number;
};

/** One storey of oak framing with daub between, from x0 to x1 and y0 to y1. */
export function framed(m: Model, f: Framing): void {
    const r = m.rng, corner = f.corner ?? 0.22, stud = f.stud ?? 0.16, d = 0.17, zc = -d / 2, t = f.timber, top = f.top, seed = r.next() * 40;
    const limed = (q: Tint): Tint => f.washed === undefined ? q : mixTint(q, f.clay, f.washed);
    const oak = limed(t), shade = f.shade, low = f.sill === false ? f.y0 : f.y0 + corner * 0.86, high = f.head === false ? f.y1 : f.y1 - corner * 0.82;
    const cap = (x: number, y: number): number => top === undefined ? y : Math.min(y, top(x));
    const tint = (x: number, y: number): Tint => shade === undefined ? oak : dye(oak, shade(x, y));
    const posts = [f.x0 + corner / 2, ...f.uprights, f.x1 - corner / 2], half = (i: number): number => (i === 0 || i === posts.length - 1 ? corner : stud) / 2;
    if (f.sill !== false) beam(m, f.x0 - 0.04, f.y0 + corner * 0.43, zc + 0.008, f.x1 + 0.04, f.y0 + corner * 0.43, zc + 0.008, corner * 0.86, d + 0.02, tint(0, f.y0), 0, 1, 0, { back: false });
    // The plate stops at a door that stands taller than the wall.
    const tall = (f.sets ?? []).filter((q) => q.kind === "door" && q.y + q.h + 0.1 > f.y1 - corner * 0.82), runs: number[][] = [];
    let start = f.x0 - 0.05;
    for (const q of tall) {
        runs.push([start, posts[q.bay] + 0.05]);
        start = posts[q.bay + 1] - 0.05;
    }
    runs.push([start, f.x1 + 0.05]);
    if (f.head !== false) for (const q of runs) beam(m, q[0], f.y1 - corner * 0.41, zc + 0.01, q[1], f.y1 - corner * 0.41, zc + 0.01, corner * 0.82, d + 0.02, tint(0, f.y1), 0, 1, 0, { back: false });
    for (let i = 0; i < posts.length; i++) {
        const x = posts[i], y1 = cap(x, high + 0.02);
        if (y1 - low < 0.12) continue;
        beam(m, x, low - 0.02, zc, x + r.spread(0.012), y1, zc, half(i) * 2 * r.range(0.93, 1.07), d, tint(x, (low + y1) / 2), 0, 1, 0, { ends: "", back: false });
        if (f.pins !== false) {
            if (f.sill !== false) pegs(m, x, f.y0 + corner * 0.5, 0.018, 0.0, 0.032, oak);
            if (f.head !== false && top === undefined) pegs(m, x, f.y1 - corner * 0.42, 0.02, 0.0, 0.032, oak);
        }
    }
    const clay = (a: number, b: number, c: number, e: number, bay: number, row: number): void => {
        const hit = (list: number[][] | undefined): boolean => list !== undefined && list.some((q) => q[0] === bay && q[1] === row);
        const raw = hit(f.mended), open = hit(f.broken), mid = (a + b) / 2, tall = cap(mid, e) - c;
        const o: Daub = { worn: raw || (f.worn ?? 1) > 8 ? 9 : clamp(Math.round((f.worn ?? 1) + r.spread(1.2)), 0, 5), foot: f.foot, shade, top: top === undefined ? undefined : (x) => Math.min(e, top(x)), hole: open ? [mid + r.spread((b - a) * 0.12), c + tall * r.range(0.42, 0.6), Math.min(b - a, tall) * 0.27] : undefined };
        daub(m, a, b, c, e, -0.02, raw ? hex(0x94836c) : f.clay, o);
    };
    for (let i = 0; i < posts.length - 1; i++) {
        const a = posts[i] + half(i) - 0.02, b = posts[i + 1] - half(i + 1) + 0.02, sets = (f.sets ?? []).filter((q) => q.bay === i);
        sets.sort((q, k) => q.y - k.y);
        let from = low, row = 0;
        const stops: number[][] = [];
        for (const v of f.rails) if (v > low + 0.12 && v < high - 0.12) stops.push([v, 0]);
        const rail = (y: number, w: number): void => {
            if (cap((a + b) / 2, y + 0.1) < y + 0.09) return;
            beam(m, a - 0.005, y, zc - 0.004, b + 0.005, y + r.spread(0.012), zc - 0.004, w, d - 0.015, tint((a + b) / 2, y), 0, 1, 0, { ends: "", back: false });
        };
        if (sets.length > 0) {
            for (const q of sets) {
                const x = (a + b) / 2, y0 = q.kind === "door" ? q.y : q.y - q.h / 2, y1 = q.kind === "door" ? q.y + q.h : q.y + q.h / 2;
                if (q.kind === "window") {
                    for (const s of stops) {
                        if (s[0] < from + 0.15 || s[0] > y0 - 0.2) continue;
                        clay(a, b, from, s[0] - 0.045, i, row++);
                        rail(s[0], stud * 0.88);
                        from = s[0] + 0.045;
                    }
                    clay(a, b, from, y0 - 0.05, i, row++);
                    window(m, x, q.y, q.w, q.h, 0.012, oak, q.window ?? {});
                    if (b - a > q.w + 0.26) {
                        // Studs either side when the window is narrower than its bay.
                        clay(a, x - q.w / 2 - 0.07, y0 - 0.06, y1 + 0.07, i, row);
                        clay(x + q.w / 2 + 0.07, b, y0 - 0.06, y1 + 0.07, i, row);
                    }
                    row++;
                } else door(m, x, q.y, q.w, q.h, 0.014, oak, q.door ?? {});
                from = y1 + (q.kind === "door" ? 0.16 : 0.06);
                if (q.kind === "door" && b - a > q.w + 0.32) {
                    clay(a, x - q.w / 2 - 0.13, low, y1 + 0.02, i, row);
                    clay(x + q.w / 2 + 0.13, b, low, y1 + 0.02, i, row);
                    row++;
                }
            }
            if (cap((a + b) / 2, high) - from > 0.08) clay(a, b, from, high + 0.02, i, row);
            continue;
        }
        for (const s of stops) {
            const y = s[0] + 0.02 * noise2(i * 3.3 + seed, s[0]);
            clay(a, b, from, y - 0.045, i, row++);
            rail(y, stud * 0.88);
            from = y + 0.045;
        }
        if (cap((a + b) / 2, high) - from > 0.05) clay(a, b, from, high + 0.02, i, row);
    }
    for (const q of f.braces ?? []) {
        const a = posts[q.bay] + half(q.bay), b = posts[q.bay + 1] - half(q.bay + 1), y0 = low + (high - low) * (q.from ?? 0), y1 = low + (high - low) * (q.to ?? 1), up = q.lean > 0;
        crook(m, up ? a - 0.01 : b + 0.01, y0 + 0.05, up ? b + 0.01 : a - 0.01, y1 - 0.05, zc + 0.012, up ? q.bow : -q.bow, stud * 0.94, d - 0.02, tint((a + b) / 2, (y0 + y1) / 2), { ends: "" });
    }
}

/** Joist ends that carry an overhanging floor, sawn square and weathered. */
export function joists(m: Model, x0: number, x1: number, y: number, z0: number, z1: number, t: Tint, step = 0.5): void {
    const n = Math.max(2, Math.round((x1 - x0) / step));
    for (let i = 0; i <= n; i++) {
        const x = x0 + ((x1 - x0) * i) / n;
        beam(m, x, y, z1, x, y, z0, 0.13, 0.17, t, 1, 0, 0, { ends: "a", step: 2 });
    }
    // Boards behind the joists and over them close the floor.
    const c = times(t, 0.45), a = x0 - 0.1, b = x1 + 0.1, u = [0.65, 0, 0.65, 0.9, 0.67, 0, 0.67, 0.9];
    plate(m, "oak", 2, 2, [a, y - 0.12, z0 + 0.12, b, y - 0.12, z0 + 0.12, a, y + 0.12, z0 + 0.12, b, y + 0.12, z0 + 0.12], u, [c, c, c, c], false, 0.02);
    plate(m, "oak", 2, 2, [a, y + 0.075, z0 + 0.1, b, y + 0.075, z0 + 0.1, a, y + 0.075, z1, b, y + 0.075, z1], u, [c, c, c, c], false, 0.02);
}

// ---- Logs and clay -----------------------------------------------------------------------------------------------------

/**
 * Log walls round a rectangle, notched at the corners. `gaps` are [side, middle, width, bottom, top]; `peak` carries the gables up, on the
 * front and back if `facing` is set and else on the ends. `squared` logs are hewn flat inside and out.
 */
export function logwork(m: Model, w: number, d: number, y0: number, y1: number, size: number, t: Tint, gaps: number[][], peak?: (z: number) => number, o: { past?: number; facing?: boolean; squared?: boolean } = {}): void {
    const past = o.past ?? 0.26;
    const r = m.rng, pitch = size * 0.9, seed = r.next() * 30;
    for (let side = 0; side < 4; side++) {
        const turn = side * Math.PI * 0.5, len = side % 2 === 0 ? w : d, off = side % 2 === 0 ? d / 2 : w / 2, ends = side % 2 === (o.facing === true ? 0 : 1);
        m.frame(off * Math.sin(turn), 0, off * Math.cos(turn), turn);
        const mine = gaps.filter((q) => q[0] === side), highest = ends && peak !== undefined ? peak(0) : y1;
        const cutLow = mine.map((): number => 1e9), cutHigh = mine.map((): number => -1e9), courses = Math.ceil((highest - pitch * 0.4 - y0 - (ends ? pitch : pitch * 0.5)) / pitch);
        for (let k = 0; k < courses; k++) {
            const y = y0 + (ends ? pitch : pitch * 0.5) + k * pitch;
            // Above the plate only the gable goes on, each log shorter than the last.
            let half = len / 2 + past * (1 + 0.25 * noise2(k * 1.7 + seed, side * 5.1));
            const gabled = y > y1 - pitch * 0.3;
            if (gabled) {
                if (!ends || peak === undefined) break;
                half = 0;
                while (half < len / 2 && peak(half + 0.05) > y + pitch * 0.5) half += 0.05;
                if (half < 0.2) break;
            }
            let runs: number[][] = [[-half, half]];
            for (let q = 0; q < mine.length; q++) {
                const g = mine[q];
                if (y + size * 0.42 < g[3] || y - size * 0.42 > g[4]) continue;
                cutLow[q] = Math.min(cutLow[q], y - pitch * 0.5);
                cutHigh[q] = Math.max(cutHigh[q], y + pitch * 0.5);
                const next: number[][] = [];
                for (const q of runs) {
                    if (q[1] <= g[1] - g[2] / 2 || q[0] >= g[1] + g[2] / 2) next.push(q);
                    else {
                        if (g[1] - g[2] / 2 - q[0] > 0.08) next.push([q[0], g[1] - g[2] / 2]);
                        if (q[1] - g[1] - g[2] / 2 > 0.08) next.push([g[1] + g[2] / 2, q[1]]);
                    }
                }
                runs = next;
            }
            const thick = size * r.range(0.93, 1.07), flip = k % 2 === 0 ? 1 : -1, bend = r.spread(0.018);
            for (const q of runs) {
                const p: number[] = [], n = Math.max(1, Math.round((q[1] - q[0]) / 1.2));
                for (let i = 0; i <= n; i++) {
                    const x = q[0] + ((q[1] - q[0]) * i) / n;
                    p.push(x, y + 0.012 * noise2(x * 0.9 + k, seed), -size * (o.squared === true ? 0.31 : 0.42) + bend * Math.sin((i / n) * 3) + 0.01 * noise2(x + k * 2.1, seed));
                }
                if (o.squared === true) hewn(m, p, thick * 0.97, size * 0.62, t, 0, 0, 1, { set: [0, 1, 3, 4, 12, 13], wane: 0.03, step: 9, back: q[1] - q[0] < 0.5 });
                else log(m, p, thick * (flip > 0 ? 1 : 0.97), t, { sides: 8, ends: "ab", taper: 0.05 * flip });
            }
        }
        if (ends) {
            // The sides that start half a course up lie on a thinner log.
            let from = -len / 2 - past * 0.8;
            for (const q of [...mine.filter((g) => g[3] < y0 + pitch * 0.4).map((g): number[] => [g[1] - g[2] / 2, g[1] + g[2] / 2]), [len / 2 + past * 0.8, 0]]) {
                hewn(m, [from, y0 + pitch * 0.26, -size * 0.31, q[0], y0 + pitch * 0.26, -size * 0.31], pitch * 0.55, size * 0.62, t, 0, 0, 1, { step: 0.9 });
                from = q[1];
            }
        }
        for (let q = 0; q < mine.length; q++) {
            const g = mine[q];
            for (const f of [[cutLow[q], g[3] + 0.03], [g[4] - 0.03, cutHigh[q]]]) {
                if (f[1] - f[0] < 0.06 || f[1] > highest) continue;
                hewn(m, [g[1] - g[2] / 2 - 0.02, (f[0] + f[1]) / 2, -size * 0.31, g[1] + g[2] / 2 + 0.02, (f[0] + f[1]) / 2, -size * 0.31], f[1] - f[0], size * 0.55, t, 0, 0, 1, { ends: "", step: 0.3, back: false });
            }
        }
        // Clay and moss pushed between the logs from within.
        const high = (x: number): number => ends && peak !== undefined ? Math.max(y1, peak(Math.abs(x)) - 0.05) : y1;
        const xs = lines(-len / 2, len / 2, 0.5, mine.flatMap((g): number[] => [g[1] - g[2] / 2, g[1] + g[2] / 2])), ys = lines(y0, highest, 0.6, mine.flatMap((g): number[] => [g[3], g[4]]));
        const pos: number[] = [], uv: number[] = [], col: Tint[] = [];
        for (const yy of ys) for (const x of xs) {
            const y = Math.min(yy, high(x));
            pos.push(x, y, -size * 0.2);
            uv.push(x + 950, y + 30);
            col.push(rgb(0.13, 0.1, 0.062));
        }
        plate(m, "daub", ys.length, xs.length, pos, uv, col, false, 0.03, (i, j) => {
            const cx = (xs[j] + xs[j + 1]) / 2, cy = (ys[i] + ys[i + 1]) / 2;
            return ys[i] < Math.max(high(xs[j]), high(xs[j + 1])) - 0.01 && !mine.some((g) => Math.abs(cx - g[1]) < g[2] / 2 && cy > g[3] && cy < g[4]);
        });
    }
    m.frame(0, 0, 0, 0);
}

export type Clay = { gaps: number[][]; worn: number; round: number; batter: number; tint: Tint; shade?: (x: number, y: number) => Tint; /** Height the roof leaves over a point of the plan. */ under?: (x: number, z: number) => number };
/**
 * Walls of trodden clay round a rectangle: thick, leaning in as they rise, with soft corners. `gaps` are [side, middle, width, bottom, top];
 * their edges are rounded off by hand and run back `deep` metres.
 */
export function clayWalls(m: Model, w: number, d: number, y0: number, y1: number, o: Clay, deep = 0.4): void {
    const r = m.rng, seed = r.next() * 40, rc = o.round, hw = w / 2, hd = d / 2;
    // The plan as one closed walk: along the front from its left end, round the corners.
    const straight = [w - 2 * rc, d - 2 * rc, w - 2 * rc, d - 2 * rc], bend = (Math.PI / 2) * rc, all = 2 * (w + d) - 8 * rc + 4 * bend;
    const walk = (s: number): number[] => {
        let q = ((s % all) + all) % all;
        for (let side = 0; side < 4; side++) {
            const turn = side * Math.PI * 0.5, c = Math.cos(turn), n = Math.sin(turn), len = straight[side], off = side % 2 === 0 ? hd : hw;
            if (q <= len) return [(q - len / 2) * c + off * n, -(q - len / 2) * n + off * c, n, c];
            q -= len;
            if (q <= bend) {
                const a = q / rc, lx = len / 2 + Math.sin(a) * rc, lz = off - rc + Math.cos(a) * rc, nx = Math.sin(a), nz = Math.cos(a);
                return [lx * c + lz * n, -lx * n + lz * c, nx * c + nz * n, -nx * n + nz * c];
            }
            q -= bend;
        }
        return [0, 0, 0, 1];
    };
    const middle = (side: number): number => {
        let s = 0;
        for (let k = 0; k < side; k++) s += straight[k] + bend;
        return s + straight[side] / 2;
    };
    const ex: number[] = [], ey: number[] = [], soft = 0.07, holes = o.gaps.map((g): number[] => [middle(g[0]) + g[1] - g[2] / 2, middle(g[0]) + g[1] + g[2] / 2, g[3], g[4]]);
    for (const g of holes) {
        ex.push(g[0] - soft, g[1] + soft);
        ey.push(g[2] - soft, g[3] + soft);
    }
    const ss = lines(0, all, 0.2, ex), ys = lines(y0, y1, 0.2, ey), pos: number[] = [], uv: number[] = [], col: Tint[] = [];
    const out = (s: number, y: number): number => o.batter * (1 - (y - y0) / (y1 - y0)) ** 1.6 + 0.035 * noise2(s * 0.8 + seed, y * 0.9) * smooth(0, 1, Math.min(s, all - s)) + 0.012 * noise2(s * 2.7, y * 2.6 + seed);
    const at = (s: number, y: number, back: number): number[] => {
        const q = walk(s), k = out(s, y) - back;
        return [q[0] + q[2] * k, o.under === undefined ? y : Math.min(y, o.under(q[0], q[1])), q[1] + q[3] * k];
    };
    const tone = (s: number, y: number, k: number): Tint => {
        const q = walk(s), c = times(o.tint, k * (1 + 0.05 * noise2(s * 0.7, y + seed)));
        return o.shade === undefined ? c : dye(c, o.shade(q[0], y));
    };
    for (const y of ys) for (const s of ss) {
        pos.push(...at(s, y, 0));
        uv.push(s + 100 * o.worn, y);
        col.push(tone(s, y, 1));
    }
    plate(m, "daub", ys.length, ss.length, pos, uv, col, false, 0.02, (i, j) => {
        const cs = (ss[j] + ss[j + 1]) / 2, cy = (ys[i] + ys[i + 1]) / 2;
        return !holes.some((g) => cs > g[0] - soft - 0.01 && cs < g[1] + soft + 0.01 && cy > g[2] - soft - 0.01 && cy < g[3] + soft + 0.01);
    });
    // Round each opening the wall turns in with a thumb-smoothed edge.
    for (const g of holes) {
        const ring: number[][] = [], n = 7, steps = [[-soft, 0], [-soft * 0.35, 0.012], [0, 0.045], [0.012, 0.11], [0.02, deep]];
        const bottom = g[2] <= y0 + 0.02;
        const path = (grow: number): number[][] => {
            const p: number[][] = [], a = g[0] - grow, b = g[1] + grow, c = bottom ? y0 : g[2] - grow, e = g[3] + grow;
            for (let i = 0; i <= n; i++) p.push([a, c + ((e - c) * i) / n]);
            for (let i = 1; i <= n; i++) p.push([a + ((b - a) * i) / n, e]);
            for (let i = 1; i <= n; i++) p.push([b, e + ((c - e) * i) / n]);
            if (!bottom) for (let i = 1; i <= n; i++) p.push([b + ((a - b) * i) / n, c]);
            return p;
        };
        const q: number[] = [], v: number[] = [], c: Tint[] = [];
        let count = 0;
        for (const s of steps) {
            const p = path(-s[0]);
            count = p.length;
            for (const k of p) {
                q.push(...at(k[0], k[1], s[1]));
                v.push(k[0] + 100 * o.worn + s[1] * 0.7, k[1] + s[1] * 0.7);
                c.push(tone(k[0], k[1], 1 - 0.1 * smooth(0, 0.3, s[1])));
            }
            ring.push([]);
        }
        plate(m, "daub", steps.length, count, q, v, c, true, 0.02);
    }
}

/** Dark floor over the rooms, so nothing shows through the gap between wall and straw. */
export function lid(m: Model, w: number, d: number, y: number): void {
    const black = rgb(0.012, 0.01, 0.008);
    plate(m, "oak", 2, 2, [-w / 2, y, d / 2, w / 2, y, d / 2, -w / 2, y, -d / 2, w / 2, y, -d / 2], [0.66, 0, 0.67, 0, 0.66, 0.1, 0.67, 0.1], [black, black, black, black], false, 0.01);
}

/** A shallow stone footing seen under timber or clay walls: a rubble strip on each side and stones at the corners. */
export function plinth(m: Model, w: number, d: number, y0: number, y1: number, t: Tint, strip: (x0: number, x1: number) => void, corners: () => void): void {
    for (let side = 0; side < 4; side++) {
        const turn = side * Math.PI * 0.5, len = side % 2 === 0 ? w : d, off = side % 2 === 0 ? d / 2 : w / 2;
        m.frame(off * Math.sin(turn), 0, off * Math.cos(turn), turn);
        strip(-len / 2, len / 2);
        // The top of the footing, a hand wider than the wall it carries.
        const pos: number[] = [], uv: number[] = [], col: Tint[] = [];
        for (const z of [0.004, -0.4]) for (let i = 0; i <= 6; i++) {
            const x = -len / 2 + (len * i) / 6;
            pos.push(x, y1 + 0.004 * noise2(x * 3, z), z);
            uv.push(64 + x, z);
            col.push(times(t, 0.8));
        }
        plate(m, "rubble", 2, 7, pos, uv, col, false, 0.02);
    }
    m.frame(0, 0, 0, 0);
    corners();
}

// ---- Things that belong to a house -------------------------------------------------------------------------------------

/** Split firewood stacked against a wall, cut ends out. Wall frame; the stack stands `deep` metres off z. */
export function firewood(m: Model, x0: number, x1: number, y0: number, high: number, z: number, deep = 0.36): void {
    const r = m.rng, bark = hex(0x6d5a47), step = 0.115;
    for (let row = 0; row < Math.floor((high - step * 0.5) / (step * 0.88)) + 1; row++) {
        const y = y0 + step * 0.5 + row * step * 0.88, sag = 0.12 * noise2(row * 0.4, 3);
        for (let x = x0 + (row % 2) * step * 0.5 + step * 0.5; x < x1 - step * 0.4; x += step * r.range(0.9, 1.12)) {
            if (y > y0 + high * (0.8 + 0.3 * noise2(x * 1.4, 7.7)) + sag) continue;
            const d = step * r.range(0.82, 1.12), out = z + deep + r.spread(0.03);
            log(m, [x, y, out, x + r.spread(0.01), y, z + 0.02], d, vary(bark, r, 0.25), { sides: 6, ends: "a", set: [0, 3, 12, 13], knobby: 0.3 });
        }
    }
    for (const x of [x0 - 0.03, x1 + 0.03]) log(m, [x, y0 - 0.2, z + deep * 0.6, x + r.spread(0.03), y0 + high + 0.12, z + deep * 0.6], 0.075, bark, { sides: 6, ends: "b" });
}

/** Ladder of two poles and split rungs, between two points of the frame. `wide` runs along X. */
export function ladder(m: Model, x: number, y0: number, z0: number, y1: number, z1: number, wide: number, t: Tint, across = false): void {
    const n = Math.round(Math.hypot(y1 - y0, z1 - z0) / 0.29);
    if (across) {
        // Hung flat on the wall: x is its left end, y0 its height, y1 its length.
        for (const e of [0, wide]) log(m, [x, y0 + e, z0, x + y1, y0 + e + 0.02, z1], 0.055, t, { sides: 6, ends: "ab" });
        for (let i = 0; i < Math.round(y1 / 0.29); i++) log(m, [x + 0.16 + i * 0.29, y0 - 0.02, z0 + 0.01, x + 0.16 + i * 0.29, y0 + wide + 0.03, z0 + 0.01], 0.03, t, { sides: 5 });
        return;
    }
    for (const e of [-wide / 2, wide / 2]) log(m, [x + e, y0, z0, x + e * 0.9, y1, z1], 0.06, t, { sides: 6, ends: "ab" });
    for (let i = 1; i < n; i++) {
        const k = i / n, y = y0 + (y1 - y0) * k, z = z0 + (z1 - z0) * k;
        log(m, [x - wide * 0.52, y, z, x + wide * 0.52, y + m.rng.spread(0.008), z], 0.032, t, { sides: 5 });
    }
}

/** A small slatted louvre astride a ridge, that lets smoke out and keeps rain in the sky. Middle at (x, y, z), ridge along X. */
export function louvre(m: Model, x: number, y: number, z: number, long: number, wide: number, high: number, t: Tint): void {
    const sooty = times(t, 0.55);
    for (const ex of [-1, 1]) for (const ez of [-1, 1]) beam(m, x + (ex * long) / 2, y - 0.35, z + (ez * wide) / 2, x + (ex * long) / 2, y + high, z + (ez * wide) / 2, 0.09, 0.09, sooty, 0, 1, 0, { ends: "" });
    const slats = Math.round(high / 0.11);
    for (let i = 0; i < slats; i++) {
        const q = y + 0.03 + i * 0.11;
        for (const ez of [-1, 1]) board(m, x - long / 2, q, z + ez * (wide / 2 - 0.01), x + long / 2, q, z + ez * (wide / 2 - 0.01), 0.12, 0.016, times(sooty, 0.9), 0, ez * 0.75, 0.66);
        for (const ex of [-1, 1]) board(m, x + ex * (long / 2 - 0.01), q, z - wide / 2, x + ex * (long / 2 - 0.01), q, z + wide / 2, 0.12, 0.016, times(sooty, 0.9), ex * 0.75, 0, 0.66);
    }
    const black = rgb(0.01, 0.009, 0.008), a = long / 2 - 0.06, b = wide / 2 - 0.06;
    for (let k = 0; k < 4; k++) {
        const c = Math.cos(k * Math.PI * 0.5), n = Math.sin(k * Math.PI * 0.5), ha = k % 2 === 0 ? a : b, off = k % 2 === 0 ? b : a, pos: number[] = [];
        for (const yy of [y - 0.3, y + high]) for (const e of [-1, 1]) pos.push(x + e * ha * c + off * n, yy, z - e * ha * n + off * c);
        plate(m, "oak", 2, 2, pos, [0.7, 0, 0.72, 0, 0.7, 0.2, 0.72, 0.2], [black, black, black, black], false, 0.01);
    }
    beam(m, x - long / 2 - 0.05, y + high + 0.03, z - wide / 2, x + long / 2 + 0.05, y + high + 0.03, z - wide / 2, 0.08, 0.09, sooty);
    beam(m, x - long / 2 - 0.05, y + high + 0.03, z + wide / 2, x + long / 2 + 0.05, y + high + 0.03, z + wide / 2, 0.08, 0.09, sooty);
}

/** Iron cross that ties a floor beam to a stone wall. */
export function wallTie(m: Model, x: number, y: number, z: number): void {
    m.beam("metal", x - 0.2, y - 0.2, z, x + 0.2, y + 0.2, z, 0.045, 0.02, iron);
    m.beam("metal", x - 0.2, y + 0.2, z, x + 0.2, y - 0.2, z, 0.045, 0.02, iron);
    m.place("metal", disc[0], x, y - 0.03, z + 0.01, 0.07, 0.03, 0.07, iron);
}

/** Lines of dirt under an eave or a sill, soot over a hearth: helpers for `shade`. */
export function sooty(x0: number, y0: number, reach: number, deep: number): (x: number, y: number) => Tint {
    return (x, y) => {
        const k = deep * smooth(reach, 0, Math.hypot((x - x0) * 1.3, Math.max(0, y0 - y) * 0.8, Math.max(0, y - y0) * 0.35)) * (0.8 + 0.3 * noise2(x * 2.1, y * 1.3));
        return rgb(1 - k, 1 - k * 1.03, 1 - k * 1.06);
    };
}

/** Upright cleft planks between sill and plate, no two alike. `gaps` leave room for openings; `top` follows a slope. */
export function staves(m: Model, x0: number, x1: number, y0: number, y1: number, z: number, t: Tint, gaps: Gap[] = [], top?: (x: number) => number, wide = 0.24): void {
    const r = m.rng, high = (x: number): number => top === undefined ? y1 : Math.min(y1, top(x)), edges: number[] = [x1];
    for (const g of gaps) edges.push(g.x - g.w / 2, g.x + g.w / 2);
    edges.sort((a, b) => a - b);
    let x = x0;
    while (x < x1 - 0.02) {
        // Planks are cut to end at the next opening.
        let w = wide * r.range(0.62, 1.35), stop = x1;
        for (const e of edges) if (e > x + 0.02) {
            stop = e;
            break;
        }
        if (stop - x - w < 0.09) w = stop - x;
        const c = x + w / 2, from: number[][] = [[y0, high(c)]];
        for (const g of gaps) {
            if (c < g.x - g.w / 2 || c > g.x + g.w / 2) continue;
            const last = from.pop()!;
            if (g.y - g.h / 2 - last[0] > 0.05) from.push([last[0], g.y - g.h / 2]);
            if (last[1] - g.y - g.h / 2 > 0.05) from.push([g.y + g.h / 2, last[1]]);
        }
        for (const q of from) if (q[1] - q[0] > 0.05) {
            const out = z + r.spread(0.012);
            board(m, c, q[0], out, c + r.spread(0.006), q[1] + r.spread(0.01), out + r.spread(0.006), w - 0.004, 0.045, t, r.spread(0.06), 1, 0, { step: q[1] - q[0] < 1.1 ? 0.24 : 0.5, wane: 0.008, tone: (k) => q[0] > y0 + 0.02 ? 1 : 0.7 + 0.32 * smooth(0, 0.3, k) });
        }
        x += w;
    }
    // What shows through the cracks.
    const black = rgb(0.02, 0.016, 0.012), xs = lines(x0, x1, 0.6, gaps.flatMap((g): number[] => [g.x - g.w / 2, g.x + g.w / 2])), ys = lines(y0, y1, 0.8, gaps.flatMap((g): number[] => [g.y - g.h / 2, g.y + g.h / 2])), pos: number[] = [], uv: number[] = [], col: Tint[] = [];
    for (const y of ys) for (const q of xs) {
        pos.push(q, Math.min(y, high(q)), z - 0.04);
        uv.push(0.66, y / 3);
        col.push(black);
    }
    plate(m, "oak", ys.length, xs.length, pos, uv, col, false, 0.01, (i, j) => {
        const cx = (xs[j] + xs[j + 1]) / 2, cy = (ys[i] + ys[i + 1]) / 2;
        return ys[i] < Math.max(high(xs[j]), high(xs[j + 1])) - 0.01 && !gaps.some((g) => Math.abs(cx - g.x) < g.w / 2 && Math.abs(cy - g.y) < g.h / 2);
    });
}

// ---- Stone buildings ---------------------------------------------------------------------------------------------------

export type Hole = { side: number; at: Gap; window?: Window; sill?: boolean };
export type Storey = {
    foot?: number; inside?: boolean; peak?: (z: number) => number; frame: Tint; shade?: (side: number, x: number, y: number) => Tint; quoins?: boolean; relief?: number;
    /** Sides to build; all four if left out. */
    sides?: number[]; ring?: number; dressed?: Tint;
};
/** Four rubble walls `thick` metres deep with cut stone at corners and openings. Sides: 0 front, 1 right, 2 back, 3 left. */
export function stoneStorey(m: Model, w: number, d: number, y0: number, y1: number, thick: number, t: Tint, holes: Hole[], o: Storey): void {
    const dressed = o.dressed ?? t;
    for (let side = 0; side < 4; side++) {
        if (o.sides !== undefined && !o.sides.includes(side)) continue;
        const turn = side * Math.PI * 0.5, len = side % 2 === 0 ? w : d, off = side % 2 === 0 ? d / 2 : w / 2, mine = holes.filter((h) => h.side === side), gable = side % 2 === 1 ? o.peak : undefined;
        const shade = o.shade, gaps = mine.map((h): Gap => h.at), high = gable === undefined ? y1 : gable(0);
        m.frame(off * Math.sin(turn), 0, off * Math.cos(turn), turn);
        rubble(m, -len / 2, len / 2, y0, high, 0, t, { gaps, foot: o.foot, top: gable === undefined ? undefined : (x) => Math.max(y1, gable(x)), shade: shade === undefined ? undefined : (x, y) => shade(side, x, y), relief: o.relief });
        for (const h of mine) {
            surround(m, h.at, 0, thick, dressed, { sill: h.sill ?? h.window !== undefined, ring: o.ring });
            if (h.window !== undefined) {
                if (h.at.arch) {
                    dark(m, h.at.x - h.at.w / 2, h.at.x + h.at.w / 2, h.at.y - h.at.h / 2, h.at.y + h.at.h / 2, -0.24, h.window.glow ?? 0.7, h.window.glass ?? false);
                    const bars = h.window.bars ?? 0;
                    for (let i = 0; i < bars; i++) {
                        const x = h.at.x - h.at.w / 2 + (h.at.w * (i + 1)) / (bars + 1), rise = h.at.w / 2 - Math.abs(x - h.at.x);
                        m.beam("metal", x, h.at.y - h.at.h / 2, -0.22, x, h.at.y + h.at.h / 2 - h.at.w / 2 + Math.sqrt(Math.max(0, h.at.w * h.at.w * 0.25 - (h.at.w / 2 - rise) ** 2)), -0.22, 0.022, 0.022, iron);
                    }
                    for (let i = 0; i < Math.floor(h.at.h / 0.5); i++) m.beam("metal", h.at.x - h.at.w / 2, h.at.y - h.at.h / 2 + 0.35 + i * 0.5, -0.215, h.at.x + h.at.w / 2, h.at.y - h.at.h / 2 + 0.35 + i * 0.5, -0.215, 0.018, 0.018, iron);
                } else window(m, h.at.x, h.at.y, h.at.w - 0.18, h.at.h - 0.18, -0.12, o.frame, h.window);
            }
        }
        if (o.inside !== true) continue;
        m.frame((off - thick) * Math.sin(turn), 0, (off - thick) * Math.cos(turn), turn + Math.PI);
        const inner = len - 2 * thick;
        rubble(m, -inner / 2, inner / 2, Math.max(y0, (o.foot ?? y0) - 0.1), high, 0, times(t, 0.86), { gaps: gaps.map((g): Gap => gap(-g.x, g.y, g.w, g.h, g.arch)), top: gable === undefined ? undefined : (x) => Math.max(y1, gable(-x)), shade: shade === undefined ? undefined : (x, y) => shade(side + 4, -x, y), bare: true });
    }
    m.frame(0, 0, 0, 0);
    if (o.quoins !== false) quoins(m, w, d, y0, y1, dressed, undefined, o.sides === undefined ? undefined : [0, 1, 2, 3].filter((c) => o.sides!.includes(c === 0 || c === 1 ? 0 : 2) || o.sides!.includes(c === 0 || c === 3 ? 1 : 3)));
}

/** Rubble chimney shaft with a slab on four short piers over the flue. Returns where its smoke starts. */
export function stack(m: Model, x: number, z: number, y0: number, y1: number, w: number, d: number, t: Tint, name: string): { name: string; x: number; y: number; z: number } {
    const soot = (_x: number, y: number): Tint => { const k = 1 - 0.55 * smooth(y1 - 0.9, y1 + 0.1, y); return rgb(k, k, k); };
    for (let side = 0; side < 4; side++) {
        const turn = side * Math.PI * 0.5, len = side % 2 === 0 ? w : d, off = side % 2 === 0 ? d / 2 : w / 2;
        m.frame(x + off * Math.sin(turn), 0, z + off * Math.cos(turn), turn);
        rubble(m, -len / 2, len / 2, y0, y1, 0, t, { ends: 0.1, relief: 0.8, shade: soot });
    }
    m.frame(x, 0, z, 0);
    quoins(m, w, d, y0, y1, t, (y) => soot(0, y).r);
    ashlar(m, 0, y1 + 0.05, 0, w + 0.2, 0.11, d + 0.2, times(t, 0.6), "fklrtb", { round: 0.03, plain: true });
    for (const ex of [-1, 1]) for (const ez of [-1, 1]) ashlar(m, ex * (w / 2 - 0.08), y1 + 0.2, ez * (d / 2 - 0.08), 0.18, 0.2, 0.18, times(t, 0.45), "fklr", { round: 0.025, plain: true });
    ashlar(m, 0, y1 + 0.345, 0, w + 0.14, 0.09, d + 0.14, times(t, 0.6), "fklrtb", { round: 0.03, plain: true });
    ashlar(m, 0, y1 + 0.44, 0, w * 0.5, 0.12, d * 0.5, times(t, 0.7), "fklrt", { round: 0.05, plain: true });
    ashlar(m, 0, y1 + 0.2, 0, w * 0.62, 0.2, d * 0.62, rgb(0.012, 0.011, 0.01), "fklr", { round: 0.02, plain: true });
    m.frame(0, 0, 0, 0);
    return { name, x, y: y1 + 0.3, z };
}

/** Turned or rounded stone: a profile of [radius, height] pairs spun about an upright axis at (x, z). */
export function turnedStone(m: Model, x: number, z: number, profile: number[][], t: Tint, sides = 12): void {
    const r = m.rng, seed = r.next() * 50, pos: number[] = [], uv: number[] = [], col: Tint[] = [], u0 = 64 + r.next() * 3, tone = vary(t, r, 0.14);
    let run = 0;
    for (let i = 0; i < profile.length; i++) {
        if (i > 0) run += Math.hypot(profile[i][0] - profile[i - 1][0], profile[i][1] - profile[i - 1][1]);
        for (let k = 0; k <= sides; k++) {
            const a = (k / sides) * Math.PI * 2, c = Math.cos(a), n = Math.sin(a), q = profile[i][0] * (1 + 0.07 * noise2(c * 1.3 + seed, n * 1.3 + profile[i][1] * 2));
            pos.push(x + n * q, profile[i][1] + 0.012 * noise2(c * 2 + seed, n * 2), z + c * q);
            uv.push(u0 + (k / sides) * 1.6, run);
            col.push(tone);
        }
    }
    plate(m, "rubble", profile.length, sides + 1, pos, uv, col, false, 0.012);
}

/** Closes the wall above a low door up to the straw. Wall frame; `under` is the height of the straw's underside at x. */
export function overdoor(m: Model, x0: number, x1: number, y0: number, z: number, under: (x: number) => number, t: Tint): void {
    const n = Math.max(3, Math.round((x1 - x0) / 0.2));
    for (let i = 0; i < n; i++) {
        const a = x0 + ((x1 - x0) * (i + 0.5)) / n, y = under(a);
        if (y - y0 > 0.04) board(m, a, y0, z, a, y, z, (x1 - x0) / n - 0.003, 0.035, t, 0, 1, 0, { step: 0.3 });
    }
}

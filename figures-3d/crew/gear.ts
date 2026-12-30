// The rescuer's hard parts: radio, buckles, rings, belt hook, zip, eyelets, badge, screws.
// Bake with `sh dev/clay.sh bake crew/gear.ts` -> assets/crew/gear.glb. Millimetres, Z up, every part faces -Y (after baking: +Z) and stands round its own origin.
// Sizes are read from the owner's picture (0.51 mm to a pixel of the sevenfold enlargement) and from the equipment sheet crew/refs/gear.png.
import { Group, Object3D, Vector2, Vector3 } from "three";
import * as s from "clay/modeling";

const v2 = (x: number, y: number): Vector2 => new Vector2(x, y);
const v3 = (x: number, y: number, z: number): Vector3 => new Vector3(x, y, z);
const all: s.Part[] = [];
function keep(part: s.Part): s.Part { for (const p of part.children.length > 0 ? part.children : [part]) s.shade(p, 28); all.push(part); return part; }

// Upright plate: an outline drawn as seen from the front (x to the right, y up), `thick` deep, its front face at y = -front.
function plate(name: string, outline: s.Profile, thick: number, front: number): s.Part {
    return s.at(s.extrude(name, outline, thick), { rx: 90, y: -front + thick });
}
function dye(part: s.Part, kind: string, color: number, roughness: number, metallic: number): s.Part { return s.material(part, kind, { color, roughness, metallic }); }
const BRASS = 0xc8963c, BLACK = 0x1b1c1f, ORANGE = 0xf07a12, YELLOW = 0xe9b021, NAVY = 0x1c2740;
const brass = (part: s.Part): s.Part => dye(part, "metal", BRASS, 0.32, 1);
const black = (part: s.Part): s.Part => dye(part, "plastic", BLACK, 0.52, 0);

// ---------------------------------------------------------------- the radio, 66 x 82 x 34 mm without its antenna
function radio(): void {
    const W = 66, H = 82, D = 34;
    // The body is a soft block: a little narrower at the bottom, front and back slightly domed.
    const outline = s.poly([v2(-W / 2 + 1.5, -H / 2), v2(W / 2 - 1.5, -H / 2), v2(W / 2, H / 2), v2(-W / 2, H / 2)], 10);
    const body = s.fillet(plate("body", outline, D, D / 2), 5.5, "all");
    // A groove round the middle, where the two halves of the case meet.
    const ringOut = s.subtractProfiles(s.offset(outline, 3), s.offset(outline, -0.7));
    s.cut(body, plate("joint", ringOut, 0.9, -2.4));
    // Five slots in the upper half of the face, as in the sharpened pictures (front and portrait).
    for (let i = 0; i < 5; i++) s.cut(body, plate("slot", s.atProfile(s.slot(41 - i * 0.4, 4.1), { x: 1.6, y: 21.5 - i * 7.4, rz: -1.5 }), 4.8, D / 2 + 0.6));
    keep(black(s.group("radio_body", body)));
    // The dark cloth behind the slots.
    keep(dye(plate("radio_mesh", s.rect(43, 38, 3), 1.0, D / 2 - 3.4), "fabric", 0x08090a, 0.95, 0));
    const mesh = all[all.length - 1]; s.transform(mesh, { x: 1.6, z: 6.7 });
    // Four screws and the small lamp.
    const screws: s.Part[] = [];
    for (const p of [v2(-15.5, 30.6), v2(18.5, 29.8)]) {
        const head = s.dome("screw", 3.8, 1.2); s.cut(head, s.at(s.box("slit", 3.6, 0.6, 1.2), { z: 0.45 })); screws.push(s.at(head, { rx: 90, x: p.x, y: -D / 2 + 0.1, z: p.y }));
    }
    keep(dye(s.group("radio_screws", ...screws), "metal", 0x8d8f93, 0.35, 1));
    // The antenna, left of the middle as he faces us, with ribs on its upper half and a round head.
    const ax = -11, az = H / 2 - 1;
    const antenna = s.revolve("antenna", s.poly([v2(0, 0), v2(8.7, 0), v2(8.7, 6), v2(7.8, 6.6), v2(7.8, 7.5), v2(8.3, 8.1), v2(8.3, 13), v2(7.4, 13.6), v2(7.4, 14.5), v2(7.9, 15.1), v2(7.9, 20), v2(7.0, 21.2), v2(5.9, 71), v2(5.9, 72), v2(7.0, 73.2), v2(7.0, 84), v2(5.2, 87.2), v2(0, 87.8)], 0.22));      // a cone with three collars at its foot and a cap
    keep(black(s.group("radio_antenna", s.at(antenna, { x: ax, z: az, y: 1 }))));
    // Two knobs with milled sides and a white mark.
    const knobs: s.Part[] = [], marks: s.Part[] = [];
    for (const k of [[-27.0, 9.5, 11], [13.5, 13.2, 17]]) {
        const knob = s.fillet(s.cylinder("knob", k[1], k[2]), 1.1, "top");
        const teeth: number = 14;
        for (let i = 0; i < teeth; i++) s.cut(knob, s.transform(s.at(s.cylinder("mill", 1.5, k[2]), { x: k[1] / 2 + 0.25, z: 3 }), { rz: i * 360 / teeth }));
        s.join(knob, s.cylinder("foot", k[1] + 1.6, 2.4)); knobs.push(s.at(knob, { x: k[0], z: H / 2 - 2.4, y: 1 }));
        marks.push(s.at(s.box("mark", 0.8, k[1] * 0.4, 0.3), { x: k[0], y: 1 - k[1] * 0.27, z: H / 2 - 2.4 + k[2] - 0.05 }));
    }
    keep(black(s.group("radio_knobs", ...knobs))); keep(dye(s.group("radio_marks", ...marks), "plastic", 0xe8e8e4, 0.6, 0));
    // On its right-hand side (left in the picture): the talk button and the small yellow one, each in a raised frame.
    const side = new s.Frame(v3(-W / 2 - 0.2, 0.5, 0), v3(-1, 0, 0), v3(0, 0, 1));
    const frame = s.fillet(s.extrude("frame", s.atProfile(s.rect(16, 50, 7), { y: 7 }), 2.6, { on: side.offset(-1.2) }), 0.9, "top");
    s.cut(frame, s.extrude("bed", s.atProfile(s.rect(11.6, 26.6, 4.6), { y: -1.5 }), 3, { on: side.offset(0.3) }), s.extrude("bed2", s.atProfile(s.rect(11.6, 11.6, 4.4), { y: 20.5 }), 3, { on: side.offset(0.3) }));
    keep(black(s.group("radio_frame", frame)));
    const talk = s.fillet(s.extrude("talk", s.atProfile(s.rect(10.4, 25.4, 4.2), { y: -1.5 }), 4.2, { on: side.offset(-0.6) }), 1.5, "top");
    for (let i = 0; i < 4; i++) s.cut(talk, s.extrude("grip", s.atProfile(s.slot(6.4, 0.9), { y: -7 + i * 3.6 }), 1, { on: side.offset(3.1) }));
    keep(dye(s.group("radio_talk", talk), "plastic", ORANGE, 0.42, 0));
    keep(dye(s.group("radio_yellow", s.fillet(s.extrude("yellow", s.atProfile(s.rect(10.2, 10.2, 4), { y: 20.5 }), 3.8, { on: side.offset(-0.6) }), 1.5, "top")), "plastic", YELLOW, 0.42, 0));
    // The clip on its back.
    const clip = s.fillet(s.extrude("clip", s.poly([v2(-12, -36), v2(12, -36), v2(14, 22), v2(-14, 22)], 4), 2.6, { on: new s.Frame(v3(0, D / 2 + 6.5, 0), v3(0, 1, 0), v3(0, 0, 1)) }), 1);
    const root = s.at(s.box("root", 22, 9, 12), { y: D / 2 + 3.5, z: 10 });
    keep(black(s.group("radio_clip", s.join(clip, root))));
}

// ---------------------------------------------------------------- the buckles
// A side-release buckle as in the sharpened picture (crew/refs/sharp_front.png): a thick plate shaped like an hourglass, with a bite above and below in which the tongue of the other half shows,
// and on each side a round-wire frame; the webbing wraps over a bar of it. Its origin is the middle of the plate. left, right: how far each frame reaches; inner: a second bar inside the right frame.
function buckle(name: string, mid: number, high: number, left: number, right: number, rod: number, bite: [number, number, number], inner?: number): void {
    const [top, deep, low] = bite, w = mid / 2, h = high / 2;
    const plateOut = s.poly([v2(-w, -h), v2(-top, -h), v2(-low, -h + deep), v2(low, -h + deep), v2(top, -h), v2(w, -h), v2(w, h), v2(top, h), v2(low, h - deep), v2(-low, h - deep), v2(-top, h), v2(-w, h)], 2.0);
    const block = s.fillet(plate("block", plateOut, 9.4, 6.0), 2.2, "all");
    for (const x of [-(w - 2.6), w - 2.6]) s.cut(block, plate("joint", s.atProfile(s.rect(0.7, high + 4), { x }), 1.1, 6.1));      // the thin line at each end, where plate and frame meet
    const tongue = s.fillet(plate("tongue", s.rect(low * 2 + 4.2, high - 2.2, 6.2), 6.0, 3.6), 2.6, "all");
    const wires: s.Part[] = [], y1 = h - rod / 2 - 0.5;
    for (const [sx, far] of [[-1, left], [1, right]]) wires.push(s.wire("frame", s.filletPath(new s.Path([v3(sx * (w - 3), 0, y1), v3(sx * (far - rod / 2), 0, y1), v3(sx * (far - rod / 2), 0, -y1), v3(sx * (w - 3), 0, -y1)]), 6.2), { diameter: rod, tip: "flat" }));
    if (inner) wires.push(s.wire("bar", new s.Path([v3(inner, 0, y1), v3(inner, 0, -y1)]), { diameter: rod, tip: "flat" }));
    keep(brass(s.group(name, block, tongue, ...wires)));
}

// ---------------------------------------------------------------- rings of thick wire
function rounded(points: Vector3[], radius: number): s.Path { return s.filletPath(new s.Path(points, true), radius); }
function rings(): void {
    // D-ring: straight bar on top, sides leaning in a little, a flat bottom with round corners.
    const d: Vector3[] = [v3(-19.6, 0, 0), v3(19.6, 0, 0)];
    for (let i = 0; i <= 6; i++) { const a = -Math.PI / 2 * i / 6; d.push(v3(7.4 + 11 * Math.cos(a), 0, -22 + 11 * Math.sin(a))); }
    for (let i = 0; i <= 6; i++) { const a = -Math.PI / 2 - Math.PI / 2 * i / 6; d.push(v3(-7.4 + 11 * Math.cos(a), 0, -22 + 11 * Math.sin(a))); }
    keep(brass(s.group("dring", s.wire("dwire", rounded(d, 4.0), { diameter: 6.9, closed: true }))));
    // The ring on the chest hangs from a roller.
    keep(brass(s.group("droller", s.at(s.fillet(s.cylinder("roller", 9.4, 33), 0.9, "all"), { ry: 90, x: -16.5 }))));
    // The upright ring at each hip, through which the belt runs.
    keep(brass(s.group("hipring", s.wire("hwire", rounded([v3(-17, 0, 31), v3(17, 0, 31), v3(17, 0, -31), v3(-17, 0, -31)], 10), { diameter: 7.0, closed: true }))));
    // The block on the belt with its J-shaped hook.
    const block = s.soften(s.box("hblock", 19, 11, 16.5), 3.9); s.at(block, { z: 0 });
    s.cut(block, s.at(s.sphere("dimple", 3.4), { y: -6.4, z: 0.5 }));
    const j = s.filletPath(new s.Path([v3(3.5, -1, 2), v3(-1.5, -1, -46), v3(-34, -1, -45), v3(-36.6, -1, -34)]), 10);
    keep(brass(s.group("belthook", block, s.wire("jwire", j, { diameter: 7.6, tips: ["flat", "round"] }))));
}

// ---------------------------------------------------------------- zip: one pair of teeth, the slider, the puller, the stop at its lower end
function zip(): void {
    const tooth = s.soften(s.box("tooth", 4.6, 2.6, 1.25), 0.35); s.join(tooth, s.at(s.cylinder("pin", 1.7, 1.7), { x: 1.4 }));
    keep(brass(s.group("ziptooth", tooth)));
    const slider = plate("slider", s.poly([v2(-4.6, -8.5), v2(4.6, -8.5), v2(7.4, 1), v2(7.8, 7.5), v2(5.2, 10), v2(-5.2, 10), v2(-7.8, 7.5), v2(-7.4, 1)], 1.6), 5.6, 4.2);
    s.cut(slider, plate("throat", s.rect(3.2, 30), 2.2, 0.6)); s.fillet(slider, 1.0, "all");
    const bridge = s.wire("bridge", s.filletPath(new s.Path([v3(0, -3.6, 6.5), v3(0, -8.4, 5.0), v3(0, -8.4, -2.5), v3(0, -3.6, -4)]), 1.6), { diameter: 2.6, tip: "flat" });
    keep(brass(s.group("zipslider", slider, bridge)));
    // The puller hangs from the bridge; its origin is the hole it hangs by.
    const pull = plate("pull", s.poly([v2(-4.4, 3.6), v2(4.4, 3.6), v2(4.9, -12), v2(6.9, -28.5), v2(5.6, -31), v2(-5.6, -31), v2(-6.9, -28.5), v2(-4.9, -12)], 1.6), 2.6, 1.3);
    s.cut(pull, plate("eye", s.atProfile(s.rect(4.9, 11.5, 1.6), { y: -4.6 }), 5, 2.5), plate("eye2", s.atProfile(s.rect(7.0, 4.6, 1.5), { y: -25.4 }), 5, 2.5)); s.fillet(pull, 0.7, "all");
    keep(brass(s.group("zippull", pull)));
    keep(brass(s.group("zipstop", s.soften(s.box("stop", 11, 4.4, 13), 1.1))));
}

// ---------------------------------------------------------------- eyelets, cord ends, the badge
function small(): void {
    const eyelet = s.revolve("eyelet", s.poly([v2(2.9, 0), v2(6.4, 0), v2(6.6, 0.7), v2(5.6, 1.7), v2(4.2, 1.9), v2(2.9, 1.0)], 0.4));
    keep(brass(s.group("eyelet", s.at(eyelet, { rx: 90 }))));
    // Badge, 75 mm across: navy field, raised gold rim, seven bars of a sound wave as in the owner's picture (middle height and length of every bar).
    const field = s.fillet(s.cylinder("field", 71, 2.6), 0.5, "top"); keep(dye(s.group("badge_field", s.at(field, { rx: 90, y: 0 })), "fabric", NAVY, 0.92, 0));
    const rim = s.torus("rim", 71, 5.2); s.scaleAxes(rim, v3(1, 1, 0.8)); keep(dye(s.group("badge_rim", s.at(rim, { rx: 90, y: 0 })), "fabric", 0xd9a441, 0.62, 0));
    const bars: s.Part[] = []; const wave = [[-21.3, -0.6, 20.5], [-13.6, -0.4, 31], [-6.6, -1.5, 37.5], [0, 3.0, 37.5], [6.8, -0.8, 42], [14.2, -1.5, 33], [21.3, -1.9, 22]];
    for (const b of wave) { const bar = s.extrude("bar", s.atProfile(s.slot(b[2], 3.7), { rz: 90, x: b[0], y: b[1] }), 1.7); s.fillet(bar, 1.0, "top"); bars.push(s.at(bar, { rx: 90, y: -2.4 })); }
    keep(dye(s.group("badge_bars", ...bars), "fabric", 0xe0a93e, 0.6, 0));
}

radio();
buckle("buckle_chest", 38, 52, 36.5, 36.5, 5.8, [12.0, 7.6, 6.6]);
buckle("buckle_belt", 31, 55, 35, 48, 6.0, [10.2, 7.8, 5.8], 26);
rings(); zip(); small();

export default function bake(): Object3D { const root = new Group(); root.name = "gear"; for (const p of all) root.add(p.mesh); return root; }

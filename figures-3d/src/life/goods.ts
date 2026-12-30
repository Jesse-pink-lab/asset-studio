// Factory things that stay where they are: vegetables in their beds, goods on the counters, barrels by the doors, haystacks. What may be knocked over
// is in loose.ts; that file also makes everything here solid.
import { Color, InstancedMesh, Material, Matrix4, Mesh, Object3D, Quaternion, Vector3 } from "three";
import { scene } from "clay";
import { assign } from "../render/materials";
import { groundHeight, siteHeight, walkHeight } from "../world/height";
import { fields, hoers, MILL, site, stalls } from "../world/layout";
import { hash1 } from "../world/noise";
import { Made, made } from "./made";
import { soon } from "../start";

export type Spot = { x: number; y: number; z: number; turn: number; size: number; tint?: number };
/** Everything placed here, for the collisions. */
export const stills: { name: string; spot: Spot }[] = [];
const m4 = new Matrix4(), own = new Matrix4(), q4 = new Quaternion(), p3 = new Vector3(), s3 = new Vector3(), up = new Vector3(0, 1, 0), shade = new Color();
function still(name: string, spots: Spot[], solid = false): void {
    const m = made[name];
    if (m === undefined || spots.length === 0) return;
    if (solid) for (const spot of spots) stills.push({ name, spot });
    soon(() => show(m, spots));
}
function show(m: Made, spots: Spot[]): void {
    m.model.scene.updateMatrixWorld(true);
    m.model.scene.traverse((o: Object3D): void => {
        if (!(o instanceof Mesh) || !(o.material instanceof Material)) return;
        const many = new InstancedMesh(o.geometry, o.material, spots.length);
        spots.forEach((s, i) => {
            m4.compose(p3.set(s.x, s.y, s.z), q4.setFromAxisAngle(up, s.turn), s3.set(s.size, s.size, s.size)).multiply(own.copy(o.matrixWorld));
            many.setMatrixAt(i, m4);
            if (s.tint !== undefined) many.setColorAt(i, shade.setHex(s.tint));
        });
        many.computeBoundingSphere();
        assign(many, { mirror: false });
        scene.add(many);
    });
}
let dice = 1;
const roll = (): number => hash1(dice++ * 3.713 + 0.29), about = (d: number): number => (roll() - 0.5) * 2 * d;
/** From a frame's own coordinates to the world. */
const out = (cx: number, cz: number, ry: number, x: number, z: number): [number, number] => [cx + x * Math.cos(ry) + z * Math.sin(ry), cz - x * Math.sin(ry) + z * Math.cos(ry)];

// ---- Kitchen gardens: cabbages, leeks and curly kale in rows ------------------------------------------------------------------------------
{
    const beds: Record<string, Spot[]> = { cabbage: [], leeks: [], kale: [] };
    fields.forEach((f, n) => {
        if (f.kind !== "cabbage") return;
        const works = hoers.filter((h) => h.field === n);
        for (let k = 0; k < Math.floor(f.d / 0.72); k++) {
            const kind = ["cabbage", "leeks", "kale"][k % 3], step = [0.56, 0.4, 0.62][k % 3];
            for (let i = 0; i < Math.floor((f.w - 0.3) / step); i++) {
                // A gap here and there where something was already cut.
                if (roll() < 0.1) continue;
                const u = -f.w / 2 + 0.36 + i * step + about(0.05), v = -f.d / 2 + 0.4 + k * 0.72 + about(0.05), [x, z] = out(f.x, f.z, f.ry, u, v);
                // Room for the gardener's feet and her hoe.
                if (works.some((h) => Math.hypot(u - h.x, v - h.z) < 0.5 || Math.hypot((u - h.x - 0.95) * 0.7, v - h.z - 0.53) < 0.33)) continue;
                beds[kind].push({ x, y: groundHeight(x, z) - 0.015, z, turn: roll() * 6.283, size: 0.78 + 0.4 * roll() });
            }
        }
    });
    for (const kind of Object.keys(beds)) still(kind, beds[kind]);
}

// ---- The market's counters ------------------------------------------------------------------------------------------------------------------
const TOP = 0.885;
function counter(i: number, x: number, z: number, turn: number, size = 1, high = 0, tint?: number): Spot {
    const s = stalls[i], [px, pz] = out(s.x, s.z, s.ry, x, z);
    return { x: px, y: groundHeight(s.x, s.z) + TOP + high, z: pz, turn: s.ry + turn, size, tint };
}
still("turnips", [counter(0, -1.08, 0.43, 0.6, 0.9)]);
still("pears", [counter(0, -0.5, 0.38, 2.1, 0.9)]);
still("apples", [counter(0, 0.1, 0.43, 1.2, 0.9)]);
still("cabbage", [0, 1, 2, 3, 4].map((i) => counter(0, 0.64 + (i % 3) * 0.27 + (i > 2 ? 0.13 : 0), 0.3 + (i > 2 ? 0.27 : 0), i * 1.7, 0.62 + 0.06 * roll())));
const DYES = [0xb5432f, 0x3d5a8c, 0xc79a3a, 0x5c7a46, 0xe9dfc8, 0x6d4460, 0xa8623a];
still("clothroll", Array.from({ length: 9 }, (_, i) => counter(1, -1.05 + (i % 5) * 0.46 + (i > 4 ? 0.23 : 0), 0.36, Math.PI / 2 + about(0.05), 1, i > 4 ? 0.135 : 0, DYES[i % 7])));
still("loaves", [counter(2, -0.98, 0.42, 0.4), counter(2, -0.42, 0.44, 2.2, 0.96)]);
still("bread", [0, 1, 2, 3].map((i) => counter(2, 0.06 + (i % 2) * 0.26, 0.28 + Math.floor(i / 2) * 0.26, i * 1.9, 0.92 + 0.12 * roll())));
still("cheese", [counter(2, 0.82, 0.44, 2.7), counter(2, 0.82, 0.44, 0.9, 0.86, 0.121), counter(2, 1.16, 0.3, 4.1, 0.8)]);

// ---- By the doors ------------------------------------------------------------------------------------------------------------------------------
function door(id: string, x: number, z: number, turn = 0, size = 1, high = 0): Spot {
    const s = site(id), [px, pz] = out(s.x, s.z, s.ry, x, z);
    return { x: px, y: Math.max(groundHeight(px, pz), siteHeight(id) - 0.4) + high, z: pz, turn: s.ry + turn, size };
}
still("barrel", [
    door("cottageE", 3.4, 3.5, 0.5), door("houseC", -2.7, 3.7, 1.2, 1.05), door("houseF", 2.9, 3.5, 2.2), door("inn", 5.0, 3.95, 0.3, 1.03), door("inn", 5.62, 3.98, 1.3, 1.03), door("inn", 5.05, 4.62, 2.6, 1.03), door("inn", 5.66, 4.64, 4.2, 1.03), door("inn", 5.32, 4.28, 0.9, 1.03, 0.8),
], true);
still("jar", [door("cottageE", 4.05, 3.65, 0.4, 0.95), door("inn", -5.6, 4.3, 2.0, 1.1)], true);
still("cookpot", [door("cottageD", -2.3, 3.35, 1.4, 1.3), door("millcottage", -2.2, 3.5, 0.6, 1.2)], true);
still("apples", [door("cottageD", -2.95, 3.4, 0.7, 1.05)], true);
still("turnips", [door("houseF", 2.1, 3.75, 0.2)], true);
// Cups on the inn's tables, where nobody's hand is.
{
    const s = site("inn"), y = groundHeight(s.x - 3.9, s.z + 5.6), y2 = groundHeight(s.x + 4.2, s.z + 5.6), cups: Spot[] = [];
    for (const [tx, ty] of [[-3.9, y], [4.2, y2]]) for (const [dx, dz] of [[-0.42, 0.22], [0.36, -0.2]]) cups.push({ x: s.x + tx + dx, y: ty + 0.77, z: s.z + 5.6 + dz, turn: roll() * 6, size: 1 });
    still("cup", cups);
}
// Bees on their shelf, grain waiting in the mill yard.
{
    const y = groundHeight(-40.2, 1.6) + 0.53;
    still("skep", [0, 1, 2].map((i): Spot => ({ x: -40.95 + i * 0.78, y, z: 1.68 + i * 0.09, turn: 0.1 + about(0.4), size: 0.94 + 0.08 * roll() })), true);
    const sacks: Spot[] = [], base = groundHeight(-24, 3);
    for (let i = 0; i < 8; i++) sacks.push({ x: MILL.x - 6.75 - (i % 3) * 0.62 - (i > 5 ? 0.3 : 0) + about(0.03), y: base + (i > 5 ? 0.5 : 0), z: 4.4 + Math.floor((i % 6) / 3) * 0.6 + (i > 5 ? 0.3 : 0) + about(0.04), turn: roll() * 6, size: 0.95 + 0.08 * roll() });
    still("sackful", sacks, true);
}

// ---- Round the farm ---------------------------------------------------------------------------------------------------------------------------
still("haystack", [[66.5, 17.5, 0.98], [70, 13.6, 0.86], [68.5, 21.5, 0.77], [-60, 45, 0.82]].map((h, i): Spot => ({ x: h[0], y: groundHeight(h[0], h[1]) - 0.06, z: h[1], turn: i * 2.1, size: h[2] })), true);
still("scarecrow", [{ x: 70, y: groundHeight(70, 27) - 0.05, z: 27, turn: 2.4, size: 1 }]);
void walkHeight;

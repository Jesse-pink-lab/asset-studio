// Where every tree and bush stands. Read by models/planting.ts, which bakes the list; bake it again after moving paths, fields or houses.
import { fieldKind, groundHeight, pathWear, riverDistance, riverHalf } from "./height";
import { forestDensity, treeFor } from "./landuse";
import { CASTLE, fields, river, sites } from "./layout";
import { hash2, noise2, smooth } from "./noise";
import { kinds } from "./species";

/** One planted tree: its row in src/world/species.ts, foot, width and height against the model, turn, how closely others stand round it (0..1), and whether its leaves have turned. */
export type Planted = { kind: number; x: number; y: number; z: number; wide: number; tall: number; turn: number; crowd: number; turning: boolean };
const row = new Map<string, number>();
kinds.forEach((k, i) => { row.set(k.id, i); });
export const trees: Planted[] = [];
function add(id: string, x: number, z: number, size: number, crowd = 0, turning = false, y = groundHeight(x, z)): void {
    // Trees in a wood grow up instead of out.
    trees.push({ kind: row.get(id)!, x, y: y - 0.08, z, wide: size * (1 - 0.2 * crowd), tall: size * (1 + 0.1 * crowd) * (0.94 + 0.12 * hash2(z, x)), turn: hash2(x, z) * 6.283, crowd, turning });
}
const clear = (x: number, z: number, room: number): boolean => {
    for (const s of sites) if (Math.hypot(x - s.x, z - s.z) < s.pad + room) return false;
    return pathWear(x, z) < 0.08 && riverDistance(x, z) - riverHalf() > 1.1;
};
/** Keeps the sight lines of the opening view free: the river with mill and bridge, and the castle above the trees. */
function blocks(x: number, z: number, top: number): boolean {
    if (x > -13 && x < 15 && z > -24 && z < 46) return true;
    const d = 52 - z, a = (x - 4) / Math.max(d, 1);
    return d > 40 && d < 420 && a > -0.24 && a < 0.06 && top > 5.4 + d * 0.158;
}

// Trees placed for the picture. The third number is the size; a fourth marks one that has turned already.
const chosen: { k: string; at: number[][] }[] = [
    { k: "oak", at: [[-11.5, 34.5, 0.92], [47, 28, 1.0], [66, -4, 1.05], [21, -62, 0.86]] },
    { k: "oak2", at: [[-34, 36, 0.98], [-47, -24, 0.9], [49, -33, 0.72]] },
    { k: "willow", at: [[-9.8, -9.5, 0.9], [20.5, 33.2, 0.98], [9.9, 9.8, 0.62], [-7.5, -38, 1.0], [34, 49, 0.95]] },
    { k: "lime", at: [[15.6, -11.8, 0.66], [35, -36.5, 0.78], [-24, -36, 0.8], [40, -3.6, 0.52]] },
    { k: "ash", at: [[8.4, -56, 0.8], [66, -30, 0.85], [-40, 8, 0.72], [-31, -42, 0.8], [-38.2, -49, 0.86], [-46, -56, 0.82], [63.5, -43, 0.84], [70.5, -49.5, 0.88]] },
    { k: "beech", at: [[29.8, -58.5, 0.66, 1], [-22, -21.5, 0.5, 1], [-41.5, -15.5, 0.62], [60, -40, 0.7]] },
    { k: "birch", at: [[49.5, -16.5, 0.72], [18.8, -39.5, 0.62, 1], [36.2, 19.6, 0.6, 1], [-34.5, -45.5, 0.95], [-42, -52.5, 0.9], [67, -46.2, 0.92], [-29.6, 47, 0.8], [-27.4, 49.6, 0.62]] },
    { k: "alder", at: [[9.6, -47, 0.8], [11.4, -44.6, 0.66], [40.5, 56.5, 0.85], [44, 58.4, 0.7], [61, 62.5, 0.9]] },
    // Cover for the raw cut where the river passes the castle hill.
    { k: "spruce", at: [[-49, -232, 0.95], [-53, -240, 1.05], [-47, -243, 0.85], [-57, -249, 1.0], [-52, -252, 1.1], [-62, -258, 0.95], [-56, -262, 1.05], [-44, -236, 0.8]] },
    { k: "fir", at: [[47.5, -77, 0.85], [26, -82, 0.9], [24.2, -72, 0.7], [48.5, -66, 0.75], [31, -86, 1]] },
    { k: "apple", at: [[-61, 15, 1], [-56, 18, 0.95], [-51, 14.5, 1.05], [-62, 23, 0.9], [-56.5, 25.5, 1.05], [-51, 22.6, 0.95], [-46, 19, 1], [-60.5, 31, 1], [-54.5, 33, 0.9], [31.8, 9.6, 0.85], [21.5, 24.8, 0.8], [68, -14, 1], [73, -18, 0.95], [72.5, -9.5, 1.05], [78, -14, 0.9], [-39.5, -2.5, 0.85]] },
];
for (const c of chosen) for (const q of c.at) add(c.k, q[0], q[1], q[2], 0, q.length > 3);

// Shrubs along banks, path edges and the feet of walls.
for (let i = 0; i < 620; i++) {
    const x = (hash2(i, 1.7) - 0.5) * 210, z = (hash2(i, 5.3) - 0.56) * 210, d = riverDistance(x, z) - riverHalf();
    if (hash2(i, 9.1) > (d > 1.4 && d < 5 ? 0.6 : 0.13) || !clear(x, z, 0.4) || Math.hypot(x - 4, z - 52) < 13 || fieldKind(x, z) > 0) continue;
    if (x > -13 && x < 15 && z > -20 && z < 46 && hash2(i, 3.3) > 0.12) continue;
    add(hash2(i, 6.4) < 0.72 ? "hazel" : "haw", x, z, 0.45 + 0.6 * hash2(i, 2.9));
}
// Alders and willows hold the banks above and below the village.
for (let i = 4; i < river.length - 4; i++) for (const side of [-1, 1]) {
    const a = river[i], b = river[i + 1], h = hash2(i, side * 3.7), len = Math.hypot(b.x - a.x, b.z - a.z), off = a.w * 0.5 + 1.7 + 2.6 * hash2(i, side + 9), x = a.x + ((b.z - a.z) / len) * off * side, z = a.z - ((b.x - a.x) / len) * off * side;
    if ((z > -50 && x < 38) || !clear(x, z, 1.5) || noise2(i * 0.21 + side * 5, 3.3) + 0.5 < h) continue;
    const kind = h < 0.09 ? "willow" : h < 0.2 ? "hazel" : "alder", size = 0.6 + 0.45 * hash2(i, side + 2), y = groundHeight(x, z);
    if (!blocks(x, z, y + 11 * size)) add(kind, x, z, size, 0, false, y);
}
// Hedges on the far sides of the fields: thorn and hazel with a standard ash or oak here and there.
const hedges: number[][] = [[0, 1, 0], [0, 0, 1], [2, 1, 0], [2, 0, -1], [2, 0, 1], [3, -1, 0], [3, 0, -1]];
fields.forEach((f, i) => {
    for (const h of hedges) {
        if (h[0] !== i && !(h[0] === 2 && f.kind === "plough" && f.x > 60)) continue;
        const long = h[1] !== 0 ? f.d : f.w, c = Math.cos(f.ry), s = Math.sin(f.ry), n = Math.round(long / 1.9);
        for (let k = 0; k <= n; k++) {
            const t = (k / n - 0.5) * long, u = h[1] * (f.w * 0.5 + 1.5) + (h[1] === 0 ? t : 0) + (hash2(k, i) - 0.5) * 0.8, v = h[2] * (f.d * 0.5 + 1.5) + (h[2] === 0 ? t : 0) + (hash2(i, k) - 0.5) * 0.8;
            const x = f.x + u * c + v * s, z = f.z - u * s + v * c, r = hash2(x, z);
            if (r < 0.1 || !clear(x, z, 0.5) || fieldKind(x, z) > 0) continue;
            add(r > 0.95 ? (r > 0.975 ? "oak" : "ash") : r < 0.62 ? "haw" : "hazel", x, z, r > 0.95 ? 0.6 : 0.42 + 0.3 * hash2(k, 7.7));
        }
    }
});
// Scrub on the castle's hill, kept low so the walls stand free.
for (let i = 0; i < 1500; i++) {
    const a = hash2(i, 12.3) * 6.283, r = CASTLE.r * (0.84 + 1.15 * hash2(i, 4.4)), x = CASTLE.x + Math.cos(a) * r, z = CASTLE.z + Math.sin(a) * r;
    if (noise2(x / 21 + 7, z / 21) + 0.25 < hash2(i, 8.8) || riverDistance(x, z) - riverHalf() < 6) continue;
    const y = groundHeight(x, z), h = hash2(i, 6.1), kind = h < 0.34 ? "haw" : h < 0.6 ? "hazel" : h < 0.78 ? "birch" : "pine", size = (h < 0.6 ? 0.8 : 0.42) * (0.7 + 0.6 * hash2(i, 9.4));
    if (y + (h < 0.6 ? 4 : 13) * size < CASTLE.y - 1 || z < CASTLE.z - 30) add(kind, x, z, size, 0, h > 0.6 && h < 0.63, y);
}
// Woods. Close spacing near by, wider on the far slopes.
function woods(step: number, from: number, to: number): void {
    const n = Math.floor((to * 2) / step);
    for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
        const x = -to + (i + 0.12 + 0.76 * hash2(i, j)) * step, z = -to + (j + 0.12 + 0.76 * hash2(j + 31, i)) * step, r = Math.hypot(x, z);
        if (r < from || r > to) continue;
        const f = forestDensity(x, z), h = hash2(i + 7.7, j + 3.1);
        // Thinner towards an edge, where bushes and young trees stand.
        if (h > f * 0.95 || f < 0.03) continue;
        const y = groundHeight(x, z), steep = r < 170 ? 0 : Math.hypot(groundHeight(x + 3, z) - y, groundHeight(x, z + 3) - y) / 3;
        if (steep > 1.25) continue;
        // The tree line: ragged, following hollows up and ridges down.
        if (y > 118 && h > 0.95 * f * smooth(176, 122, y + 26 * noise2(x / 70, z / 70 + 4) + 18 * steep)) continue;
        const crowd = smooth(0.25, 0.85, f) * smooth(165, 110, y), id = treeFor(x, z, y, steep, f, hash2(i + 1.3, j + 9.9)), small = id === "haw" || id === "hazel";
        const old = 0.5 + 0.5 * noise2(x / 38 + 11, z / 38), size = small ? 0.75 + 0.5 * hash2(i + 4, j) : (0.62 + 0.3 * hash2(i + 4, j) + 0.22 * old) * (0.7 + 0.3 * crowd) * (step > 8 ? 1.12 : 1);
        if (r < 170 && !clear(x, z, 2)) continue;
        if (blocks(x, z, y + (small ? 4 : 16) * size)) continue;
        add(id, x, z, size, crowd, hash2(i + 5.5, j + 2.2) > (id === "beech" || id === "birch" ? 0.92 : 0.966), y);
    }
}
woods(6.5, 58, 430);
woods(9, 430, 640);
woods(11.5, 640, 1040);

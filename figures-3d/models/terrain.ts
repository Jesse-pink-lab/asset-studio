// The ground: a fine grid round the settlement and a ring of hills out to the horizon.
import { BufferGeometry, Float32BufferAttribute, Group, Mesh, MeshStandardMaterial, Object3D, Uint32BufferAttribute } from "three";
import { groundHeight } from "../src/world/height";
import { forestDensity } from "../src/world/landuse";

function grid(half: number, n: number): BufferGeometry {
    const side = n + 1, step = (half * 2) / n;
    const wide = side + 2;
    const h = new Float32Array(wide * wide);
    for (let j = 0; j < wide; j++) for (let i = 0; i < wide; i++) h[j * wide + i] = groundHeight(-half + (i - 1) * step, -half + (j - 1) * step);
    const pos = new Float32Array(side * side * 3), nor = new Float32Array(side * side * 3), col = new Float32Array(side * side * 3);
    for (let j = 0; j < side; j++) {
        for (let i = 0; i < side; i++) {
            const o = (j * side + i) * 3, c = (j + 1) * wide + i + 1;
            pos[o] = -half + i * step;
            pos[o + 1] = h[c];
            pos[o + 2] = -half + j * step;
            const nx = (h[c - 1] - h[c + 1]) / (2 * step), nz = (h[c - wide] - h[c + wide]) / (2 * step);
            const l = 1 / Math.sqrt(nx * nx + nz * nz + 1);
            nor[o] = nx * l;
            nor[o + 1] = l;
            nor[o + 2] = nz * l;
            col[o] = forestDensity(pos[o], pos[o + 2]);
        }
    }
    const index = new Uint32Array(n * n * 6);
    let k = 0;
    for (let j = 0; j < n; j++) {
        for (let i = 0; i < n; i++) {
            const a = j * side + i, b = a + 1, c = a + side, d = c + 1;
            index[k] = a; index[k + 1] = c; index[k + 2] = b; index[k + 3] = b; index[k + 4] = c; index[k + 5] = d;
            k += 6;
        }
    }
    const g = new BufferGeometry();
    g.setAttribute("position", new Float32BufferAttribute(pos, 3));
    g.setAttribute("normal", new Float32BufferAttribute(nor, 3));
    g.setAttribute("color", new Float32BufferAttribute(col, 3));
    g.setIndex(new Uint32BufferAttribute(index, 1));
    return g;
}

function ring(): BufferGeometry {
    const around = 560, rows = 128;
    const pos: number[] = [], nor: number[] = [], col: number[] = [], index: number[] = [];
    for (let j = 0; j <= rows; j++) {
        const t = j / rows;
        const r = 112 * Math.pow(1650 / 112, t);
        for (let i = 0; i <= around; i++) {
            const a = (i / around) * Math.PI * 2;
            const x = Math.cos(a) * r, z = Math.sin(a) * r;
            const e = Math.max(0.6, r * 0.012);
            const h = groundHeight(x, z);
            const inside = Math.abs(x) < 127 && Math.abs(z) < 127;
            pos.push(x, inside ? h - 0.7 : h, z);
            const nx = (groundHeight(x - e, z) - groundHeight(x + e, z)) / (2 * e), nz = (groundHeight(x, z - e) - groundHeight(x, z + e)) / (2 * e);
            const l = 1 / Math.sqrt(nx * nx + nz * nz + 1);
            nor.push(nx * l, l, nz * l);
            col.push(forestDensity(x, z), 0, 0);
        }
    }
    const side = around + 1;
    for (let j = 0; j < rows; j++) {
        for (let i = 0; i < around; i++) {
            const a = j * side + i, b = a + 1, c = a + side, d = c + 1;
            index.push(a, b, c, b, d, c);
        }
    }
    const g = new BufferGeometry();
    g.setAttribute("position", new Float32BufferAttribute(pos, 3));
    g.setAttribute("normal", new Float32BufferAttribute(nor, 3));
    g.setAttribute("color", new Float32BufferAttribute(col, 3));
    g.setIndex(index);
    return g;
}

export default function bake(): Object3D {
    const root = new Group();
    const near = new Mesh(grid(128, 400), new MeshStandardMaterial({ vertexColors: true }));
    near.name = "near";
    const far = new Mesh(ring(), new MeshStandardMaterial({ vertexColors: true }));
    far.name = "far";
    root.add(near, far);
    return root;
}

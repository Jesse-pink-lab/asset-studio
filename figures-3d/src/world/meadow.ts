// Grass that follows the camera, and everything planted low: grain, flowers, reeds, weeds, ferns, litter and stones.
import { BufferGeometry, DoubleSide, Float32BufferAttribute, InstancedMesh, Matrix4, Mesh, Quaternion, ShaderMaterial, Vector3, Vector4 } from "three";
import { assets, scene } from "clay";
import { herbs, lit, sprayMaps, viewer } from "../render/foliage";
import { maps } from "../render/globals";
import { assign, LAYER_UNDER } from "../render/materials";
import light from "../render/glsl/light.glsl";
import leaves from "../render/glsl/foliage.glsl";
import head from "../render/glsl/surface.head.glsl";
import grassVert from "../render/glsl/grass.vert.glsl";
import grassFrag from "../render/glsl/grass.frag.glsl";
import { soon } from "../start";
import { Rng } from "./noise";
import sprays from "./sprays.json";

const look = { value: new Vector3(0, 0, -1) };
export function tendMeadow(at: Vector3, forward: Vector3): void {
    viewer.uEye.value.copy(at);
    look.value.copy(forward);
}

/** A square of tiles that wraps round the camera and is drawn between two distances. With `cuts` 0 it holds photographed tufts, otherwise single blades. */
function ring(tile: number, side: number, count: number, cuts: number, near: number, far: number, tall: number, wide: number, seed: number): void {
    const r = new Rng(seed), pos: number[] = [], nor: number[] = [], uv: number[] = [], idx: number[] = [], tuft = cuts === 0;
    for (let i = 0; i < count; i++) {
        const rx = r.next() - 0.5, rz = r.next() - 0.5, sd = r.next(), h = tuft ? 0.42 + 0.95 * Math.pow(r.next(), 1.7) : r.range(0.45, 1.15), w = wide * r.range(0.7, 1.25), b = pos.length / 3;
        if (tuft) {
            for (const c of [0, 1]) for (const y of [0, 1]) for (const x of [-1, 1]) pos.push(x, y, c);
            for (const c of [b, b + 4]) idx.push(c, c + 1, c + 3, c, c + 3, c + 2);
        } else {
            for (let k = 0; k < cuts; k++) {
                const t = k / cuts, narrow = 1 - 0.55 * t * t;
                pos.push(-narrow, t, 0, narrow, t, 0);
            }
            pos.push(0, 1, 0);
            for (let k = 0; k < cuts - 1; k++) {
                const q = b + k * 2;
                idx.push(q, q + 1, q + 2, q + 1, q + 3, q + 2);
            }
            const q = b + (cuts - 1) * 2;
            idx.push(q, q + 1, q + 2);
        }
        for (let k = b; k < pos.length / 3; k++) {
            nor.push(rx, rz, sd);
            uv.push(h, w);
        }
    }
    const g = new BufferGeometry();
    g.setAttribute("position", new Float32BufferAttribute(pos, 3));
    g.setAttribute("normal", new Float32BufferAttribute(nor, 3));
    g.setAttribute("uv", new Float32BufferAttribute(uv, 2));
    g.setIndex(idx);
    const ringed = { ...lit, tHeight: { value: maps.height }, tGround: { value: maps.ground }, uEye: viewer.uEye, uLook: look, uRing: { value: new Vector4(tile, side, near, far) }, uTall: { value: tall } };
    const cells = [sprays.clump[0], sprays.clump[1], sprays.herb[0], sprays.herb[1]].map((c): Vector4 => new Vector4(c[0], c[1], c[2], c[3]));
    const m = tuft
        ? new ShaderMaterial({ name: "tufts", lights: true, side: DoubleSide, alphaToCoverage: true, uniforms: { ...ringed, tPhoto: { value: sprayMaps.photo }, uCells: { value: cells } }, vertexShader: "#define TUFT\n" + grassVert, fragmentShader: "#define TUFT\n" + head + light + leaves + grassFrag })
        : new ShaderMaterial({ name: "grass", lights: true, side: DoubleSide, uniforms: ringed, vertexShader: grassVert, fragmentShader: head + light + leaves + grassFrag });
    const mesh = new InstancedMesh(g, m, side * side), at = new Matrix4();
    for (let j = 0; j < side; j++) for (let i = 0; i < side; i++) mesh.setMatrixAt(j * side + i, at.makeTranslation(i, 0, j));
    mesh.frustumCulled = false;
    mesh.receiveShadow = true;
    mesh.castShadow = false;
    scene.add(mesh);
}
soon(() => ring(1.6, 16, 900, 3, 0, 12, 0.36, 0.0042, 1));
soon(() => ring(3.2, 20, 760, 2, 11, 31, 0.36, 0.0095, 2));
soon(() => ring(8, 20, 900, 2, 29, 78, 0.36, 0.024, 3));
soon(() => ring(20, 14, 1500, 1, 74, 138, 0.42, 0.07, 4));
soon(() => ring(3.2, 18, 300, 0, 0, 28, 0.36, 0.22, 5));
soon(() => ring(8, 18, 640, 0, 25, 70, 0.38, 0.27, 6));

// ---- Planted patches, laid out by models/meadow.ts -------------------------------------------------------------------

const plants = assets.gltf("assets/models/meadow.glb").scene;
function sow(name: string, sway: number, fade: number, role: { cast?: boolean; mirror?: boolean; under?: boolean; lawn?: boolean; mown?: boolean }): void {
    const patch = plants.getObjectByName("p_" + name), spots = plants.getObjectByName("s_" + name);
    if (!(patch instanceof Mesh) || !(spots instanceof Mesh)) throw new Error("no planting called " + name);
    const p = spots.geometry.getAttribute("position")!, s = spots.geometry.getAttribute("_spot")!, mesh = new InstancedMesh(patch.geometry, herbs(sway, fade, role.lawn ?? false, role.mown ?? false), p.count);
    const at = new Matrix4(), q = new Quaternion(), foot = new Vector3(), size = new Vector3(), up = new Vector3(0, 1, 0);
    let n = 0;
    for (let i = 0; i < p.count; i++) {
        // The list is filled up with empty entries.
        if (s.getY(i) <= 0) continue;
        mesh.setMatrixAt(n, at.compose(foot.set(p.getX(i), p.getY(i), p.getZ(i)), q.setFromAxisAngle(up, s.getX(i)), size.setScalar(s.getY(i))));
        n++;
    }
    mesh.count = n;
    assign(mesh, { cast: role.cast ?? false, sun: false, mirror: role.mirror ?? false });
    if (role.under === true) mesh.layers.enable(LAYER_UNDER);
    mesh.frustumCulled = false;
    scene.add(mesh);
}
sow("wheat", 0.4, 900, { cast: true, mown: true });
for (const name of ["daisy", "poppy", "buttercup", "knapweed"]) sow(name, 0.17, 120, { lawn: true });
for (const name of ["parsley", "tuft"]) sow(name, 0.24, 130, { cast: true, mirror: true, lawn: true });
sow("reed", 0.3, 220, { cast: true, mirror: true, under: true });
sow("nettle", 0.12, 110, { cast: true });
sow("dock", 0.08, 70, { cast: true });
sow("verge", 0.16, 100, { cast: true });
sow("rosette", 0.02, 40, {});
sow("fern", 0.12, 90, { cast: true });
sow("litter", 0, 46, {});
sow("strays", 0, 34, {});
sow("straw", 0, 60, {});
sow("stone", 0, 48, {});

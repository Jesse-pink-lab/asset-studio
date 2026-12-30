// Where walls, floors and fences stand, read off the finished models on a quarter-metre grid. For bake scripts only.
import { Mesh, Object3D, Vector3 } from "three";
import { assets } from "clay";
import { groundHeight } from "../../src/world/height";
import { site } from "../../src/world/layout";

const STEP = 0.25, SIDE = 1024;
/** 0 free, 1 house wall, 2 fence or anything else that stands about, 3 indoors. */
export const solid = new Uint8Array(SIDE * SIDE);
export const cellOf = (x: number, z: number): number => {
    const i = Math.floor(x / STEP + SIDE / 2), j = Math.floor(z / STEP + SIDE / 2);
    return i < 0 || j < 0 || i >= SIDE || j >= SIDE ? -1 : j * SIDE + i;
};
function outline(model: Object3D, id: string): void {
    const s = site(id), c = Math.cos(s.ry), sn = Math.sin(s.ry), xs: number[] = [], zs: number[] = [], p = new Vector3();
    model.updateMatrixWorld(true);
    model.traverse((o: Object3D): void => {
        if (!(o instanceof Mesh)) return;
        const a = o.geometry.getAttribute("position")!;
        for (let i = 0; i < a.count; i++) {
            const y = a.getY(i);
            if (y < -0.4 || y > 0.8) continue;
            p.set(a.getX(i), y, a.getZ(i)).applyMatrix4(o.matrixWorld);
            xs.push(p.x);
            zs.push(p.z);
            const k = cellOf(s.x + p.x * c + p.z * sn, s.z - p.x * sn + p.z * c);
            if (k >= 0) solid[k] = 1;
        }
    });
    if (xs.length < 8) return;
    const ox = [...xs].sort((a, b) => a - b), oz = [...zs].sort((a, b) => a - b), at = (v: number[], q: number): number => v[Math.floor((v.length - 1) * q)];
    for (let x = at(ox, 0.05) + 0.35; x < at(ox, 0.95) - 0.35; x += 0.2) for (let z = at(oz, 0.05) + 0.35; z < at(oz, 0.95) - 0.35; z += 0.2) {
        const k = cellOf(s.x + x * c + z * sn, s.z - x * sn + z * c);
        if (k >= 0) solid[k] = 3;
    }
}
function things(model: Object3D, high: number): void {
    const low = new Float32Array(SIDE * SIDE).fill(1e9), p = new Vector3();
    model.updateMatrixWorld(true);
    model.traverse((o: Object3D): void => {
        if (!(o instanceof Mesh)) return;
        const a = o.geometry.getAttribute("position")!;
        for (let i = 0; i < a.count; i++) {
            p.set(a.getX(i), a.getY(i), a.getZ(i)).applyMatrix4(o.matrixWorld);
            const k = cellOf(p.x, p.z);
            if (k >= 0) low[k] = Math.min(low[k], p.y);
        }
    });
    for (let k = 0; k < low.length; k++) {
        if (low[k] > 1e8 || solid[k] !== 0) continue;
        const x = ((k % SIDE) + 0.5 - SIDE / 2) * STEP, z = (Math.floor(k / SIDE) + 0.5 - SIDE / 2) * STEP;
        if (low[k] < groundHeight(x, z) + high) solid[k] = 2;
    }
}
/** Which of the two the last look-up found. */
export const near = { kind: 0 };
/** Distance to the nearest wall or fence. */
export function nearWall(x: number, z: number): number {
    let best = 9;
    near.kind = 0;
    for (let j = -5; j <= 5; j++) for (let i = -5; i <= 5; i++) {
        const k = cellOf(x + i * STEP, z + j * STEP);
        if (k < 0 || solid[k] === 0) continue;
        if (solid[k] === 3) { if (i === 0 && j === 0) return 0; continue; }
        const d = Math.hypot(i, j) * STEP;
        if (d < best) {
            best = d;
            near.kind = solid[k];
        }
    }
    return best;
}

outline(assets.gltf("assets/models/mill.glb").scene, "mill"); outline(assets.gltf("assets/models/inn.glb").scene, "inn"); outline(assets.gltf("assets/models/houseB.glb").scene, "houseB");
outline(assets.gltf("assets/models/houseC.glb").scene, "houseC"); outline(assets.gltf("assets/models/cottageD.glb").scene, "cottageD"); outline(assets.gltf("assets/models/cottageE.glb").scene, "cottageE");
outline(assets.gltf("assets/models/houseF.glb").scene, "houseF"); outline(assets.gltf("assets/models/houseG.glb").scene, "houseG"); outline(assets.gltf("assets/models/houseH.glb").scene, "houseH");
outline(assets.gltf("assets/models/millcottage.glb").scene, "millcottage"); outline(assets.gltf("assets/models/smithy.glb").scene, "smithy"); outline(assets.gltf("assets/models/barn.glb").scene, "barn");
outline(assets.gltf("assets/models/granary.glb").scene, "granary"); outline(assets.gltf("assets/models/chapel.glb").scene, "chapel");
things(assets.gltf("assets/models/yards.glb").scene, 1.0); things(assets.gltf("assets/models/flume.glb").scene, 0.5); things(assets.gltf("assets/models/bridge.glb").scene, 0.6); things(assets.gltf("assets/models/tales.glb").scene, 0.5);

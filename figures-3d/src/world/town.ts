// Loads the buildings, stands them on their plots, and gathers the marked places on them: lamps, chimneys, the bell.
import { Mesh, Object3D, Vector3 } from "three";
import { assets, scene } from "clay";
import { assign, dress, Role, terrainMaterial } from "../render/materials";
import { CASTLE, site } from "./layout";
import { siteHeight } from "./height";

export type Mark = { name: string; at: Vector3; ry: number };
export const marks: Mark[] = [];
export function mark(name: string): Mark {
    for (const m of marks) if (m.name === name) return m;
    throw new Error("no mark called " + name);
}

const land = assets.gltf("assets/models/terrain.glb");
land.scene.traverse((o: Object3D): void => {
    if (!(o instanceof Mesh)) return;
    o.material = terrainMaterial;
    assign(o, { under: o.name === "near", cast: o.name === "near" });
});
scene.add(land.scene);

function gather(root: Object3D, id: string, ry: number): void {
    root.traverse((o: Object3D): void => {
        const kind = o.name.split("_")[0];
        if (kind === "smoke" || o.name.startsWith("lamp_") || o.name === "bell" || o.name === "hoist" || o.name === "fire" || o.name === "anvil") {
            if (o instanceof Mesh) return;
            marks.push({ name: id + "." + o.name, at: o.getWorldPosition(new Vector3()), ry });
        }
    });
}

/** Every house by name, for anything that must keep out of its walls. */
export const buildings = new Map<string, Object3D>();
function stand(id: string, root: Object3D, role: Role): void {
    const s = site(id);
    buildings.set(id, root);
    root.position.set(s.x, siteHeight(id), s.z);
    root.rotation.y = s.ry;
    dress(root, role);
    scene.add(root);
    gather(root, id, s.ry);
}

stand("mill", assets.gltf("assets/models/mill.glb").scene, { under: true });
stand("inn", assets.gltf("assets/models/inn.glb").scene, {});
stand("houseB", assets.gltf("assets/models/houseB.glb").scene, {});
stand("houseC", assets.gltf("assets/models/houseC.glb").scene, {});
stand("cottageD", assets.gltf("assets/models/cottageD.glb").scene, {});
stand("cottageE", assets.gltf("assets/models/cottageE.glb").scene, {});
stand("houseF", assets.gltf("assets/models/houseF.glb").scene, {});
stand("houseG", assets.gltf("assets/models/houseG.glb").scene, {});
stand("houseH", assets.gltf("assets/models/houseH.glb").scene, {});
stand("millcottage", assets.gltf("assets/models/millcottage.glb").scene, {});
stand("smithy", assets.gltf("assets/models/smithy.glb").scene, {});
stand("barn", assets.gltf("assets/models/barn.glb").scene, {});
stand("granary", assets.gltf("assets/models/granary.glb").scene, {});
stand("chapel", assets.gltf("assets/models/chapel.glb").scene, {});

/** Models baked in world coordinates. */
export function lay(id: string, root: Object3D, role: Role): void {
    dress(root, role);
    scene.add(root);
    gather(root, id, 0);
}
lay("bridge", assets.gltf("assets/models/bridge.glb").scene, { under: true });
lay("flume", assets.gltf("assets/models/flume.glb").scene, { under: true });
lay("rocks", assets.gltf("assets/models/rocks.glb").scene, { under: true, sun: false });
lay("square", assets.gltf("assets/models/square.glb").scene, {});
lay("tales", assets.gltf("assets/models/tales.glb").scene, { mirror: false });
lay("yards", assets.gltf("assets/models/yards.glb").scene, { under: true });
const castle = assets.gltf("assets/models/castle.glb").scene;
castle.position.set(CASTLE.x, CASTLE.y - 0.5, CASTLE.z);
castle.rotation.y = 0.25;
dress(castle, { cast: false, sun: false });
scene.add(castle);

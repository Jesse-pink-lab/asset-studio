// The list of trees as a point per tree: position is the foot, _plant holds kind, width, height and turn, _stand crowding and turned leaves.
import { BufferGeometry, Float32BufferAttribute, Mesh, MeshBasicMaterial, Object3D, Uint32BufferAttribute } from "three";
import { trees } from "../src/world/planting";

export default function bake(): Object3D {
    // A mesh needs whole triangles, so the list is filled up to a multiple of three with entries of no kind.
    const n = Math.ceil(trees.length / 3) * 3, pos = new Float32Array(n * 3), plant = new Float32Array(n * 4), stand = new Float32Array(n * 2), index = new Uint32Array(n);
    for (let i = 0; i < n; i++) {
        index[i] = i;
        if (i >= trees.length) {
            pos[i * 3] = i;
            plant[i * 4] = -1;
            continue;
        }
        const t = trees[i];
        pos[i * 3] = t.x; pos[i * 3 + 1] = t.y; pos[i * 3 + 2] = t.z;
        plant[i * 4] = t.kind; plant[i * 4 + 1] = t.wide; plant[i * 4 + 2] = t.tall; plant[i * 4 + 3] = t.turn;
        stand[i * 2] = t.crowd; stand[i * 2 + 1] = t.turning ? 1 : 0;
    }
    const g = new BufferGeometry();
    g.setAttribute("position", new Float32BufferAttribute(pos, 3));
    g.setAttribute("_plant", new Float32BufferAttribute(plant, 4));
    g.setAttribute("_stand", new Float32BufferAttribute(stand, 2));
    g.setIndex(new Uint32BufferAttribute(index, 1));
    const m = new Mesh(g, new MeshBasicMaterial());
    m.name = "planting";
    console.log("trees", trees.length);
    return m;
}

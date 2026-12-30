// Materials for eyes that turn: the clear film only adds light, the shade under the lids only takes it away.
import { Color, Mesh, MeshStandardMaterial, Object3D } from "three";
import { filmMaterial } from "../render/materials";

const under = new MeshStandardMaterial({ color: new Color(0xffffff), roughness: 1, metalness: 0, transparent: true, vertexColors: true, depthWrite: false });
/** Gives the eyes of a newly made person their wetness and their shade; returns the parts that only matter from near. */
export function shine(root: Object3D): Mesh[] {
    const near: Mesh[] = [];
    root.traverse((o: Object3D): void => {
        if (!(o instanceof Mesh)) return;
        if (o.name.startsWith("film")) { o.material = filmMaterial; o.castShadow = false; o.renderOrder = 2; near.push(o); }
        if (o.name === "shade") { o.material = under; o.castShadow = false; o.renderOrder = 1; near.push(o); }
        if (o.name === "eyes") o.castShadow = false;
    });
    return near;
}

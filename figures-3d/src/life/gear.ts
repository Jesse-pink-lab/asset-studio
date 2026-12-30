// The tool chest: what people hold. Where the factory made a better version of a tool ("held_NAME", fitted to the same hands), that one is used.
import { Group, Object3D } from "three";
import { assets } from "clay";
import { dress } from "../render/materials";
import { made } from "./made";

const tools = assets.gltf("assets/models/hand.glb").scene;
export function tool(name: string): Object3D {
    const old = tools.getObjectByName(name), own = made["held_" + name] ?? (old === undefined ? made[name] : undefined), g = new Group();
    if (own !== undefined) {
        g.add(own.model.scene.clone());
        // What glows still comes from the old one.
        const hot: Object3D[] = [];
        if (old !== undefined) old.traverse((q: Object3D): void => { if (q.name.startsWith("glow")) hot.push(q); });
        for (const q of hot) g.add(q.clone());
    } else if (old !== undefined) g.add(old.clone());
    else throw new Error("no tool " + name);
    dress(g, {});
    return g;
}

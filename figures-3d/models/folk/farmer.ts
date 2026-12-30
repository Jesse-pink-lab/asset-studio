import { Object3D } from "three";
import { hex } from "../lib/kit";
import { person } from "../lib/person";

export default function bake(): Object3D {
    return person({ name: "farmer", height: 1.74, girth: 1.0, skin: hex(0xd49a74), hair: hex(0x5b3d26), coat: hex(0x6f7a45), under: hex(0xd8cba8), legs: hex(0x6a5a46), boots: hex(0x4a3626), belt: hex(0x5a3d28), skirt: "tunic", sleeve: "long", hat: "straw", hatTint: hex(0xcaa85e), beard: 0.3, long: false, seed: 7 });
}

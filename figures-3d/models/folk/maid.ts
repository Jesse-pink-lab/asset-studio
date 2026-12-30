import { Object3D } from "three";
import { hex } from "../lib/kit";
import { person } from "../lib/person";

export default function bake(): Object3D {
    return person({ name: "maid", height: 1.63, girth: 0.93, skin: hex(0xe6b898), hair: hex(0xa8652e), coat: hex(0x84463a), under: hex(0xe9dfc8), legs: hex(0x6a5a46), boots: hex(0x4a3626), belt: hex(0x5a3d28), skirt: "gown", sleeve: "long", hat: "none", hatTint: hex(0xeae2d0), beard: 0, long: true, shawl: hex(0xc7a45c), seed: 13 });
}

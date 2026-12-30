import { Object3D } from "three";
import { hex } from "../lib/kit";
import { person } from "../lib/person";

export default function bake(): Object3D {
    return person({ name: "boy", height: 1.24, girth: 1.06, skin: hex(0xe8b896), hair: hex(0xb0823e), coat: hex(0x7d8c5a), under: hex(0xe0d6bc), legs: hex(0x7a6a52), boots: hex(0x5a4230), belt: hex(0x5a3d28), skirt: "tunic", sleeve: "rolled", hat: "none", hatTint: hex(0x7a6a52), beard: 0, long: false, child: true, seed: 23 });
}

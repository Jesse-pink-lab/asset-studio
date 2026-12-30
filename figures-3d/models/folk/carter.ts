import { Object3D } from "three";
import { hex } from "../lib/kit";
import { person } from "../lib/person";

export default function bake(): Object3D {
    return person({ name: "carter", height: 1.77, girth: 1.04, skin: hex(0xcf946e), hair: hex(0x7a4a28), coat: hex(0x7a4034), under: hex(0xd8cba8), legs: hex(0x4f4a44), boots: hex(0x3d2c20), belt: hex(0x4a3222), skirt: "tunic", sleeve: "long", hat: "felt", hatTint: hex(0x4a4238), beard: 0.7, long: false, seed: 9 });
}

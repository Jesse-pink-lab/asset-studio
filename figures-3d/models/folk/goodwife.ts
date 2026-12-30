import { Object3D } from "three";
import { hex } from "../lib/kit";
import { person } from "../lib/person";

export default function bake(): Object3D {
    return person({ name: "goodwife", height: 1.62, girth: 1.1, skin: hex(0xd8a282), hair: hex(0x8a8078), coat: hex(0x5c6b3e), under: hex(0xe0d6bc), legs: hex(0x6a5a46), boots: hex(0x3d2c20), belt: hex(0x4a3222), skirt: "gown", sleeve: "rolled", hat: "hood", hatTint: hex(0x7a3f35), beard: 0, long: false, apron: hex(0xd2c39c), seed: 17 });
}

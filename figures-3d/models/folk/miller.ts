import { Object3D } from "three";
import { hex } from "../lib/kit";
import { person } from "../lib/person";

export default function bake(): Object3D {
    return person({ name: "miller", height: 1.76, girth: 1.16, skin: hex(0xd9a27e), hair: hex(0x8a7a66), coat: hex(0xcdbd9a), under: hex(0xe6dcc4), legs: hex(0x7a6a52), boots: hex(0x4a3524), belt: hex(0x5a3d28), skirt: "tunic", sleeve: "rolled", hat: "coif", hatTint: hex(0xe2d8c2), beard: 0.9, long: false, apron: hex(0xe6dfcc), seed: 3 });
}

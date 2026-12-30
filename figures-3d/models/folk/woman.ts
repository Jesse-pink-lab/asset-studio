import { Object3D } from "three";
import { hex } from "../lib/kit";
import { person } from "../lib/person";

export default function bake(): Object3D {
    return person({ name: "woman", height: 1.66, girth: 0.96, skin: hex(0xe0b090), hair: hex(0x6d4526), coat: hex(0x47627c), under: hex(0xe6dcc4), legs: hex(0x6a5a46), boots: hex(0x4a3626), belt: hex(0x7a5a3a), skirt: "gown", sleeve: "long", hat: "coif", hatTint: hex(0xeae2d0), beard: 0, long: false, apron: hex(0xe6dfcc), seed: 11 });
}

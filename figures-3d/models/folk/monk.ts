import { Object3D } from "three";
import { hex } from "../lib/kit";
import { person } from "../lib/person";

export default function bake(): Object3D {
    return person({ name: "monk", height: 1.75, girth: 1.08, skin: hex(0xdaa684), hair: hex(0x5a4a3c), coat: hex(0x5a4432), under: hex(0xcbb890), legs: hex(0x5a4432), boots: hex(0x4a3626), belt: hex(0xcdb98c), skirt: "robe", sleeve: "long", hat: "cowl", hatTint: hex(0x4d3a2a), beard: 0.6, long: false, seed: 19 });
}

import { Object3D } from "three";
import { hex } from "../lib/kit";
import { person } from "../lib/person";

export default function bake(): Object3D {
    return person({ name: "smith", height: 1.8, girth: 1.14, skin: hex(0xc88a66), hair: hex(0x2e2119), coat: hex(0x5d4a3c), under: hex(0xb8a684), legs: hex(0x3f3a36), boots: hex(0x33261c), belt: hex(0x3a2a1e), skirt: "tunic", sleeve: "rolled", hat: "none", hatTint: hex(0x5d4a3c), beard: 1.0, long: false, apron: hex(0x6b4427), seed: 5 });
}

import { Object3D } from "three";
import { hex } from "../lib/kit";
import { person } from "../lib/person";

export default function bake(): Object3D {
    return person({ name: "girl", height: 1.18, girth: 1.06, skin: hex(0xecc0a0), hair: hex(0xc9964a), coat: hex(0xc08a3c), under: hex(0xeae2d0), legs: hex(0x7a6a52), boots: hex(0x5a4230), belt: hex(0x7a4a3a), skirt: "gown", sleeve: "long", hat: "none", hatTint: hex(0x7a6a52), beard: 0, long: true, child: true, seed: 29 });
}

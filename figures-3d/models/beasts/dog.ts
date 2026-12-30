import { smooth } from "../../src/world/noise";
import { blendTint, hex } from "../lib/kit";
import { beast } from "../lib/beast";
export default function bake() {
    const black = hex(0x231d1a), white = hex(0xe2dccf), tan = hex(0x8a5a34);
    return beast({ name: "dog", long: 0.48, tall: 0.54, chest: 0.115, belly: 0.1, rump: 0.105, leg: 0.023, neck: 0.18, neckUp: 0.92, neckR: 0.07, head: 0.23, headR: 0.066, muzzle: 0.03, ear: 0.095, earDrop: -0.35, tail: 0.36, tailR: 0.026, wool: 0.012, mane: 0, horns: 0, hump: 0, step: 0.0138, stride: 0.44, pace: 0.74,
        coat: (x, y, z, part) => {
            if (part === "muzzle") return z > 0.62 ? hex(0x120e0d) : white;
            if (part === "leg" || part === "hoof") return y < 0.2 ? white : tan;
            if (part === "head") return blendTint(white, black, smooth(0.012, 0.024, Math.abs(x)));
            if (part === "ear" || part === "tail") return black;
            return blendTint(white, black, smooth(0.2, 0.12, z) + smooth(0.42, 0.5, y) * 0.0);
        } });
}

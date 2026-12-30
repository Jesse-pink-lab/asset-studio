import { noise2, smooth } from "../../src/world/noise";
import { blendTint, hex } from "../lib/kit";
import { beast } from "../lib/beast";
export default function bake() {
    const red = hex(0x7c4426), white = hex(0xddd3c2), nose = hex(0xb98a78), hoof = hex(0x2c2420);
    return beast({ name: "cow", long: 1.36, tall: 1.34, chest: 0.33, belly: 0.4, rump: 0.34, leg: 0.056, neck: 0.5, neckUp: 0.24, neckR: 0.175, head: 0.48, headR: 0.135, muzzle: 0.088, ear: 0.2, earDrop: 0.5, tail: 0.88, tailR: 0.03, wool: 0, mane: 0, horns: 0.27, hump: 0.06, step: 0.033, stride: 0.28, pace: 1.5, udder: true,
        coat: (x, y, z, part) => {
            if (part === "hoof") return hoof;
            if (part === "muzzle") return nose;
            const patch = smooth(-0.04, 0.06, noise2(x * 1.7 + 4, z * 1.9 + y * 1.4) + 0.08 * noise2(x * 9, z * 9));
            const c = part === "head" ? blendTint(red, white, smooth(0.05, 0.03, Math.abs(x)) * 0.95) : part === "leg" ? blendTint(white, red, patch * 0.4) : blendTint(white, red, patch);
            const n = 0.92 + 0.12 * noise2(x * 14, z * 14 + y * 11);
            return { r: c.r * n, g: c.g * n, b: c.b * n };
        } });
}

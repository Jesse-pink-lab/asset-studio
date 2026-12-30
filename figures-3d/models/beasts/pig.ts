import { noise2 } from "../../src/world/noise";
import { hex } from "../lib/kit";
import { beast } from "../lib/beast";
export default function bake() {
    const pink = hex(0xd9a08a), mud = hex(0x5d4636);
    return beast({ name: "pig", long: 0.78, tall: 0.68, chest: 0.22, belly: 0.25, rump: 0.23, leg: 0.038, neck: 0.2, neckUp: 0.1, neckR: 0.17, head: 0.32, headR: 0.13, muzzle: 0.062, ear: 0.14, earDrop: 0.05, tail: 0.17, tailR: 0.012, wool: 0, mane: 0, horns: 0, hump: 0, step: 0.022, stride: 0.3, pace: 0.86,
        coat: (x, y, z, part) => {
            if (part === "hoof") return mud;
            const k = Math.max(0, Math.min(1, (0.34 - y) * 2.4 + 0.55 * noise2(x * 7, z * 7 + y * 5)));
            const s = part === "muzzle" ? 0.9 : 1;
            return { r: (pink.r * (1 - k) + mud.r * k) * s, g: (pink.g * (1 - k) + mud.g * k) * s * s, b: (pink.b * (1 - k) + mud.b * k) * s * s };
        } });
}

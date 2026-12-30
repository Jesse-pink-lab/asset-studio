import { noise2 } from "../../src/world/noise";
import { hex } from "../lib/kit";
import { beast } from "../lib/beast";
export default function bake() {
    const wool = hex(0xddd2bb), face = hex(0x3a322b), hoof = hex(0x241e1a);
    return beast({ name: "sheep", long: 0.74, tall: 0.78, chest: 0.23, belly: 0.26, rump: 0.235, leg: 0.03, neck: 0.25, neckUp: 0.72, neckR: 0.115, head: 0.25, headR: 0.078, muzzle: 0.046, ear: 0.13, earDrop: 0.62, tail: 0.2, tailR: 0.034, wool: 0.034, mane: 0, horns: 0, hump: 0, step: 0.021, stride: 0.34, pace: 1.0,
        coat: (x, y, z, part) => {
            if (part === "hoof") return hoof;
            if (part === "head" || part === "muzzle" || part === "ear" || part === "leg") return face;
            const n = 0.84 + 0.2 * noise2(x * 16, z * 16 + y * 9) + 0.06 * noise2(x * 5, z * 5);
            const dirt = Math.max(0, 0.55 - y) * 0.5;
            return { r: wool.r * n * (1 - dirt * 0.5), g: wool.g * n * (1 - dirt * 0.62), b: wool.b * n * (1 - dirt * 0.8) };
        } });
}

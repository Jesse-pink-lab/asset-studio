import { noise2 } from "../../src/world/noise";
import { hex } from "../lib/kit";
import { beast } from "../lib/beast";
export default function bake() {
    const bay = hex(0x6d4124), dark = hex(0x251a14), hoof = hex(0x2a221c), sock = hex(0xcfc4b0);
    return beast({ name: "horse", long: 1.42, tall: 1.52, chest: 0.31, belly: 0.33, rump: 0.33, leg: 0.06, neck: 0.72, neckUp: 0.86, neckR: 0.17, head: 0.58, headR: 0.125, muzzle: 0.082, ear: 0.17, earDrop: -0.75, tail: 0.98, tailR: 0.04, wool: 0, mane: 0.26, horns: 0, hump: 0.05, step: 0.034, stride: 0.33, pace: 1.24,
        coat: (x, y, z, part) => {
            if (part === "hoof") return hoof;
            if (part === "mane" || part === "tail") return dark;
            if (part === "muzzle") return hex(0x3a2820);
            if (part === "leg") return z < 0 && y < 0.36 ? sock : y < 0.6 ? dark : bay;
            if (part === "head" && Math.abs(x) < 0.024 && z > 0.98) return sock;
            const n = 0.9 + 0.16 * noise2(x * 6, z * 5 + y * 5);
            return { r: bay.r * n, g: bay.g * n, b: bay.b * n };
        } });
}

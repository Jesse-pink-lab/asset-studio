import { noise2 } from "../../src/world/noise";
import { hex } from "../lib/kit";
import { fowl } from "../lib/fowl";
export default function bake() {
    const rust = hex(0x9a5a2c), dark = hex(0x4a2c1c), gold = hex(0xc08a42);
    return fowl({ name: "hen", size: 0.46, neck: 0.24, neckR: 0.062, tail: 0.24, comb: true, bill: "peck", legs: true, paint: (x, y, z, p) => {
        const n = 0.84 + 0.3 * noise2(x * 22, z * 22 + y * 17), c = p === "tail" ? dark : p === "neck" || p === "head" ? gold : rust;
        return { r: c.r * n, g: c.g * n, b: c.b * n };
    } });
}

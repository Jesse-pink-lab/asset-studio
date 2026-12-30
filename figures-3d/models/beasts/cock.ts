import { noise2 } from "../../src/world/noise";
import { hex } from "../lib/kit";
import { fowl } from "../lib/fowl";
export default function bake() {
    const red = hex(0x7a3016), green = hex(0x12291f), gold = hex(0xd08c30);
    return fowl({ name: "cock", size: 0.55, neck: 0.32, neckR: 0.068, tail: 0.46, comb: true, bill: "peck", legs: true, paint: (x, y, z, p) => {
        const n = 0.84 + 0.3 * noise2(x * 22, z * 22 + y * 17), c = p === "tail" || (p === "body" && y < 0) ? green : p === "neck" || p === "head" ? gold : red;
        return { r: c.r * n, g: c.g * n, b: c.b * n };
    } });
}

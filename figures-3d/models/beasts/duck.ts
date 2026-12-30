import { noise2 } from "../../src/world/noise";
import { hex } from "../lib/kit";
import { fowl } from "../lib/fowl";
export default function bake() {
    const grey = hex(0xa79e8e), green = hex(0x163a2a), chest = hex(0x5a3222), white = hex(0xe2dccf);
    return fowl({ name: "duck", size: 0.56, neck: 0.17, neckR: 0.058, tail: 0.06, comb: false, bill: "flat", legs: false, paint: (x, y, z, p) => {
        const n = 0.88 + 0.22 * noise2(x * 22, z * 22 + y * 17), c = p === "head" ? green : p === "neck" ? (y < 0.25 ? white : green) : z > 0.18 ? chest : p === "tail" ? white : grey;
        return { r: c.r * n, g: c.g * n, b: c.b * n };
    } });
}
